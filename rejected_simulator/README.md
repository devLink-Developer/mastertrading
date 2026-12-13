# Simulación permanente de señales descartadas

Dos observadores independientes de solo lectura en PostgreSQL, uno por cuenta. No usan claves de BingX, no envían órdenes ni mensajes y no ajustan la estrategia. El historial comienza el 13 de diciembre de 2026 a las 00:17 UTC. Los identificadores de inicio de compose.yml corresponden a las dos bases de Devlink.

## Interpretación

Se capturan las señales guardadas con sufijo _long o _short. Los filtros previos que no generan un registro y las señales neutras quedan fuera. Se esperan siete minutos para conciliar órdenes y se revisan evidencias tardías.

- rechazo_registrado indica un bloqueo vinculado por ID. rechazo_exchange identifica una orden rechazada.
- sin_orden significa que falta una orden vinculada. El motivo estimado usa el perfil al importar la señal y puede diferir de la configuración histórica.
- modulo se analiza por separado para evitar contar cada componente como una entrada adicional.
- orden_real e incierta se excluyen de los retornos. Una orden vinculada sin rechazo se excluye incluso si se canceló.
- pendiente indica que sigue abierta la conciliación. En cada horizonte también se informa cuántas candidatas esperan precios o vencimiento.

Se entra en la apertura del minuto siguiente y se evalúan 15, 30 y 60 minutos con dos minutos de margen para consolidar precios. Objetivo 0,8 %, stop 1,2 %, prioridad al stop en caso de empate. Comisión 0,05 % y deslizamiento 0,02 % por lado, estrés con 0,10 % total por lado. Se incluye financiación histórica. Los huecos quedan para reintento. Los retornos individuales se expresan en puntos básicos en el resumen y en fracciones en CSV.

Cada cartera parte del último patrimonio observado y usa hasta cuatro posiciones sin apalancamiento, con mínimos de contrato y una por símbolo hasta el vencimiento. Las carteras por origen son escenarios independientes. La simulación no reproduce la cola de órdenes, salidas dinámicas ni posiciones reales simultáneas.

## Operación en Devlink

Desde /opt/trading_bot/rejected_simulator, definir el comando en la sesión de shell.

```sh
dc() { sudo -n docker compose --env-file /dev/null -f compose.yml "$@"; }
dc ps
dc logs --tail=3
dc exec -T main python report.py 24
dc exec -T eudy python report.py 168 --csv > eudy.csv
```

El CSV contiene una fila por horizonte calculado o una sin resultado si aún no hay ninguno. Las horas son UTC, en CSV se usa tiempo Unix. El informe automático de 24 horas se guarda en /var/lib/mastertrading-rejected/{main,eudy}/data/status.json. Cada ciclo espera 60 segundos después de finalizar. Revisar errores y última lectura si el contenedor figura unhealthy. La base ledger.sqlite conserva 180 días de señales y resultados, con tres días de caché de mercado. Los cursores y la clave única por señal y horizonte permiten reiniciar sin duplicar resultados.

## Instalación y mantenimiento

Los dos stacks de trading deben estar disponibles con sus redes y bases propias. Ejecutar la provisión inicial desde esta carpeta. Revisar los identificadores de inicio antes de usar otra base.

```sh
sudo -n sh provision.sh
dc build main
dc up -d --no-build --pull never main eudy
dc exec -T -e TMPDIR=/out main python -m unittest test_observer
dc ps
```

Para actualizar el código repetir la construcción y el arranque. Para detener solo los observadores usar `dc stop main eudy`. Se conservan las bases y los archivos de acceso. No incluir el archivo reader en informes ni copias del código.
