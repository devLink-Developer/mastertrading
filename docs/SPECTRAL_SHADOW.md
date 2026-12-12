# Comparación de señales de tendencia en Main DEMO

Ejecutar en Main con fechas UTC y extremo final exclusivo.

    python manage.py report_spectral_shadow --start 2026-11-28 --end 2026-12-12

La consulta lee velas y señales ya guardadas. Para observar datos posteriores al despliegue, usar el 13 de diciembre de 2026 como inicio y un día completo posterior como fin. No hay tareas de trading ni cambios de pesos. La ejecución es manual y permite repetir intervalos de hasta 60 días.

Se toma la primera señal direccional del allocator con contribución de trend no nula en la misma dirección. Se simula entrada al próximo open de 5m y salida al open 60 minutos después. Se omiten oportunidades solapadas por moneda en ambas variantes, aunque el filtro haya rechazado la primera. Cada entrada usa el mismo nominal. Se descuentan 5 puntos básicos de comisión y 2 de deslizamiento por lado, o 10 puntos totales por lado en estrés. No se incluyen funding, stops, límites de lote ni filtros de ejecución. La suma de puntos básicos no es el retorno de una cuenta.

Se necesitan 145 cierres consecutivos de las ocho monedas para calcular 144 retornos logarítmicos. Se compara el mayor autovalor de la matriz de correlación con el borde superior de Marchenko-Pastur para ruido independiente de varianza unitaria. Es una referencia heurística. Se requiere además entropía espectral normalizada inferior a 0,90 en el promedio de retornos escalados por su volatilidad, excluyendo la frecuencia cero. La dirección debe coincidir con la suma de los últimos 12 retornos de ese promedio. Los datos faltantes se excluyen de ambas variantes y se informan en missing.

Los umbrales son experimentales. El análisis es retrospectivo sobre velas almacenadas que pueden haber sido revisadas. Las monedas pueden compartir movimientos y los recuentos no representan observaciones independientes. Comparar promedio, suma, actividad y sensibilidad a costos antes de considerar cambios de ejecución.
