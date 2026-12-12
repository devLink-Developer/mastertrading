# Microestructura de BingX en Main DEMO

Proceso de observación independiente. Sólo suscribe datos públicos de XRP, ADA, SOL, DOGE, ENA y LINK. No recibe el archivo de credenciales ni envía órdenes. El contenedor sólo recibe MODE del entorno principal. SQLite conserva 30 días de eventos en el volumen de Docker. Los datos crudos se mantienen en memoria durante unos seis minutos.

Desde /opt/trading_bot en Devlink, el informe de las últimas 24 horas se obtiene con

```bash
bash micro_scalping/compare.sh
```

El comando lee resultados de Main DEMO con PnL conocido para los mismos activos y el mismo período. Las entradas y duraciones pueden diferir. Los promedios están en puntos básicos sobre el nominal antes de financiación. Un grupo sin observaciones carece de estimación.

## Diseño

- Seis minutos de preparación después de cada conexión. Al inicio de cada minuto se compara el último minuto completo de transacciones con el máximo y mínimo de los cinco anteriores. Se excluyen cruces dobles. Un barrido con regreso al interior genera una observación.
- El subconjunto filtered requiere desequilibrio de cinco niveles y flujo firmado normalizado a diez segundos de al menos 15 % a favor, precio favorable frente a VWAP del último minuto y recorrido al centro superior a 14 pb. Se reporta también el grupo completo que contiene al filtrado.
- Cada entrada se estudia con un máximo nominal de 2,50 USDT y mínimos de contrato congelados el 12/12/2026. Son oportunidades independientes que pueden solaparse. Sumar los resultados de salidas alternativas duplicaría exposición.
- Taker toma la punta opuesta del primer libro con marca del servidor al menos 150 ms después de la recepción de la señal. Maker intenta publicar en la punta original, rechaza cruces y exige una transacción agresora posterior más allá del límite antes de tres segundos. La profundidad de cola, las ejecuciones parciales y la latencia real del envío son desconocidas. Los retrasos de health miden recepción menos marca de construcción del mensaje.
- Salidas taker a 10, 30 y 60 segundos. flow sale desde los diez segundos ante inversión simultánea de flujo y libro o a los 60 segundos. Se suponen comisiones de 2 pb maker y 5 pb taker. La prueba de estrés resta otros 4 pb. La financiación queda fuera del cálculo.
- La comparación de salidas exige los cuatro cierres de cada entrada simulada. Los intentos fallidos se informan aparte. Por símbolo, dirección y variante se marca insufficient por debajo de 50 casos, discard si la media bajo estrés es no positiva y review en otro caso. Es una clasificación exploratoria sin activación automática. La evaluación posterior requiere una muestra independiente.
- Un hueco de profundidad mayor a cuatro segundos reinicia la conexión y descarta las observaciones inconclusas. Revisar resets y antigüedad del último evento al interpretar el informe.

## Operación

```bash
sudo -n docker compose --env-file .env -p trading_bot_micro -f docker-compose.micro.yml up -d --build micro
sudo -n docker compose --env-file .env -p trading_bot_micro -f docker-compose.micro.yml logs --tail 5 micro
sudo -n docker compose --env-file .env -p trading_bot_micro -f docker-compose.micro.yml stop micro
python -m unittest discover -s micro_scalping
```

No usar el entorno de Eudy. Detener el observador conserva el volumen. El proceso de trading principal funciona independientemente.
