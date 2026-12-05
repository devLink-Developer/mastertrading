from datetime import timedelta
from unittest.mock import patch

import httpx
from django.test import TestCase, override_settings
from django.utils import timezone

from core.models import AiFeedbackEvent, ApiProviderConfig, Instrument
from execution import eudy_ai_shadow as shadow
from execution.models import Order, Position
from marketdata.models import Candle


@override_settings(EUDY_AI_SHADOW_ENABLED=True)
class EudyShadowTests(TestCase):
    def setUp(self):
        self.profile = ApiProviderConfig.objects.create(name_alias="eudy-shadow-test",provider="openai",api_key="test")
        ctx = {"account_alias":"eudy","service":"bingx","risk_namespace":shadow.NAMESPACE,
               "ai_enabled":True,"ai_provider_config_id":self.profile.pk}
        self.ctx = self.enterContext(patch("execution.eudy_ai_shadow.get_runtime_exchange_context",return_value=ctx))
        self.start = timezone.now()
        self.rows = []
        for symbol, close in (("BTCUSDT",101),("ETHUSDT",102)):
            inst = Instrument.objects.create(symbol=symbol,base=symbol[:-4],quote="USDT",exchange="bingx")
            end = self.start.replace(second=0,microsecond=0)-timedelta(minutes=1)
            for ts, price in ((end-timedelta(minutes=15),100),(end,close)):
                Candle.objects.create(instrument=inst,timeframe="1m",ts=ts,open=price,close=price,
                                      low=price,high=price,volume=1)
            self.rows.append({"symbol":symbol,"side":"buy","placed":symbol=="BTCUSDT","fee_bps":5,
                              "spread_bps":2,"expires_at":(self.start+timedelta(minutes=2)).isoformat()})
        self.order = Order.objects.create(instrument=inst,side="buy",type="stop_market",qty=3,price=98,
                                         reduce_only=True,correlation_id="existing-stop",status="new")
        self.position = Position.objects.create(instrument=inst,qty=3,avg_price=100)

    def state(self):
        return list(Order.objects.values()),list(Position.objects.values())

    def test_no_query_for_one_candidate_or_another_account(self):
        shadow.save_cycle(self.rows[:1],self.start,10,100)
        self.assertFalse(AiFeedbackEvent.objects.exists())
        shadow.save_cycle(self.rows,self.start,10,100)
        self.ctx.return_value["account_alias"]="ricardo"
        with patch.object(shadow,"_ask") as ask:
            self.assertEqual(shadow.process_one(),"disabled")
            ask.assert_not_called()

    def test_async_selection_cost_and_trade_isolation(self):
        before=self.state()
        shadow.save_cycle(self.rows,self.start,10,100)
        response={"status":"completed","output_text":'{"pick":"ETHUSDT","reason":"Strong relative move"}',
                  "usage":{"input_tokens":100,"output_tokens":10,"input_tokens_details":{"cached_tokens":0}}}
        with patch.object(shadow,"_ask",return_value=response) as ask:
            self.assertEqual(shadow.process_one(),"ok")
            self.assertEqual(shadow.process_one(),"idle")
            ask.assert_called_once()
        data=AiFeedbackEvent.objects.get().payload_json
        self.assertEqual((data["pick"],data["bot_pick"],data["strength_pick"]),("ETHUSDT","BTCUSDT","ETHUSDT"))
        self.assertAlmostEqual(data["api_cost_usd"],.000225)
        self.assertEqual(self.state(),before)

    def test_incomplete_comparison_is_not_billed(self):
        self.rows[0]["fee_bps"]=None
        shadow.save_cycle(self.rows,self.start,10,100)
        with patch.object(shadow,"_ask") as ask:
            self.assertEqual(shadow.process_one(),"unavailable")
            ask.assert_not_called()
        self.assertEqual(AiFeedbackEvent.objects.get().payload_json["api_cost_usd"],0)

    def test_timeout_or_out_of_credit_does_not_retry_or_change_trading(self):
        before=self.state()
        request=httpx.Request("POST","https://api.openai.com/v1/responses")
        for exc in [httpx.ReadTimeout("test"),httpx.HTTPStatusError("test",request=request,
                    response=httpx.Response(429,request=request))]:
            with self.subTest(error=type(exc).__name__):
                shadow.save_cycle(self.rows,self.start,10,100)
                with patch.object(shadow,"_ask",side_effect=exc) as ask:
                    self.assertEqual(shadow.process_one(),"error")
                    self.assertEqual(shadow.process_one(),"idle")
                    ask.assert_called_once()
                self.assertEqual(self.state(),before)

    def test_late_paid_response_and_expired_unpaid_cycle(self):
        before=self.state()
        shadow.save_cycle(self.rows,self.start,10,100)
        reply={"status":"completed","output_text":'{"pick":"BTCUSDT","reason":"test"}',
               "usage":{"input_tokens":10,"output_tokens":5}}
        # Only advance the clock when the remote answer arrives.
        clock=self.enterContext(patch.object(shadow.timezone,"now",return_value=self.start))
        def late(*args):
            clock.return_value=self.start+timedelta(minutes=5)
            return reply
        with patch.object(shadow,"_ask",side_effect=late):
            self.assertEqual(shadow.process_one(),"late")
        self.assertGreater(AiFeedbackEvent.objects.get().payload_json["api_cost_usd"],0)
        shadow.save_cycle(self.rows,self.start,10,100)
        with patch.object(shadow,"_ask") as ask:
            self.assertEqual(shadow.process_one(),"expired")
            ask.assert_not_called()
        self.assertEqual(self.state(),before)
