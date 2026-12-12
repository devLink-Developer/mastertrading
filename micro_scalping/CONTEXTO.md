# Interés abierto y señales de tendencia en Main DEMO

El observador sólo consulta datos públicos. Se ejecuta en Devlink en el proyecto trading_bot_context y no tiene claves de exchange. La captura termina el 23/01/2027 a las 00:00 UTC. La evaluación se ejecuta bajo demanda desde /opt/trading_bot.

```bash
sudo -n docker compose --env-file .env -p trading_bot_context -f docker-compose.context.yml up -d --build context
sudo -n docker compose --env-file .env -p trading_bot_context -f docker-compose.context.yml logs --tail 8 context
sudo -n docker compose exec -T web python manage.py review_market_context
```

Se escribe en tmp/context/market.sqlite. Cada minuto se registra el cambio horario de contratos de BTCUSDT en Binance, con puntos 30 y 90 minutos antes de la apertura simulada. En BingX se leen cinco niveles del libro, hasta 500 transacciones recientes, funding indicado y velas de cinco minutos. La decisión sólo admite datos recibidos antes de la señal y con una toma iniciada como máximo 100 segundos antes. Son muestras puntuales de presión. Un barrido observado no demuestra una liquidación.

- oi acepta un aumento estricto de contratos. No determina la dirección de la entrada.
- combined exige además presión favorable en libro y flujo firmado de los últimos 30 segundos, un único sentido de barrido entre las tres velas previas contra sus cinco anteriores y un cierre que rompa el extremo favorable de la vela anterior. Rechaza funding indicado desfavorable superior a un punto básico si la siguiente liquidación cae dentro del horizonte. Son umbrales experimentales.
- pending_raw_signals cuenta señales aún sin horizonte completo. Incluye repeticiones y señales sin validar importe ni cupo. No representa órdenes.
- groups compara sólo entradas elegibles del control de 180 minutos, con cuatro cupos nominales de 2,50 USDT y costos de la prueba original. No sustituye descartes. Cada filtro tiene su propio baseline con observaciones suficientes. Para aislar el efecto adicional de combined, comparar con oi_on_complete_data. Los faltantes y señales previas a la captura se excluyen. Los fallos de condiciones pueden coincidir.
- Las decisiones se reconstruyen en cada consulta. No se envían órdenes ni se modifica Eudy. Sin muestra suficiente no se estima rentabilidad. Revisar cobertura, costos estresados y caída máxima antes de sacar conclusiones.
