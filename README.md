# Actividad Autónoma 5 — Diagnóstico y preparación de datos (Macrodatos, Unidad 3)

Autor: Ruben Dario Casa Casa — Ciencias de Datos e Inteligencia Artificial, UNACH.

Preparación de datos de una red de sensores con PySpark en modo local.

## Contenido
- `aa5_preparacion_datos.py`: script completo (carga, perfilado, reglas, limpieza, integración, calidad, almacenamiento).
- `registro_ejecucion_aa5.txt`: salida completa de la ejecución.
- `datos_originales/`: archivos de entrada sin modificar.
- `resultados/`: dataset preparado, registros en revisión, indicadores de calidad, reglas y conciliación.
- `evidencias/`: capturas de la ejecución en la terminal de VS Code.
- `Casa_Ruben_Informe_AA5.docx`: informe técnico.

## Ejecución
```
python -m pip install pyspark
python aa5_preparacion_datos.py
```
Requiere Java 17 y Python 3.

## Resultado
40 recibidos − 2 duplicados = 38 conservados = 27 utilizables + 11 en revisión.
