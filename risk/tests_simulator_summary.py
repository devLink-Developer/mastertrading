import json
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock
from risk.simulator_summary import append_simulation


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.now=datetime.now(timezone.utc)
        row=dict(senales=2,operaciones=1,neto_usdt=-.01,descartes={})
        self.data=dict(cuenta="eudy",horas=24,utc=self.now.isoformat(),errores=[],
                       estados=dict(sin_orden=2,rechazo_registrado=1),
                       resumen=dict(individual=dict(n=2),pendientes=1,cartera=row),
                       estrategias_60m=dict(combinaciones={"trend+carry":row},
                                            componentes={"<a>":dict(row,neto_usdt=.1)}))

    def show(self, alias="eudy", message="LIVE"):
        path=Mock()
        path.read_text.return_value=json.dumps(self.data)
        return append_simulation(message,alias,path,self.now)

    def test_result(self):
        text=self.show()
        for item in ("-0.010000 USDT","+0.100000 USDT","Tendencia + Carry","&lt;a&gt;",
                     "Sin orden 2","Pendientes 1"):
            self.assertIn(item,text)

    def test_guards(self):
        self.assertNotIn("USDT",self.show("rortigoza"))
        self.data["utc"]="2000-01-01T00:00:00+00:00"
        self.assertNotIn("USDT",self.show())
        self.data={}
        self.assertTrue(self.show().startswith("LIVE"))

    def test_size_and_minimum(self):
        self.data["resumen"]["cartera"].update(operaciones=0,descartes={"minimo":2})
        self.assertIn("por mínimo",self.show())
        self.assertLessEqual(len(self.show(message="🟢"*2010).encode("utf-16-le")),8192)
