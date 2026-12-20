# -*- coding: utf-8 -*-
"""
Actividad Autónoma 5 - Macrodatos (Unidad 3, Tema 1)
Diagnóstico y preparación de datos para el análisis (red de sensores)

Ejecución desde la terminal de Visual Studio Code:
    python aa5_preparacion_datos.py

Secciones:
    1. Configuración
    2. Carga de datos
    3. Perfilado y diagnóstico
    4. Definición de reglas de preparación
    5. Limpieza y transformación
    6. Integración y enriquecimiento
    7. Evaluación comparativa de la calidad
    8. Generación y almacenamiento de resultados
"""

# ==========================================================================
# 1. CONFIGURACIÓN
# ==========================================================================
import os
import sys
from pathlib import Path

# Mismo intérprete de Python para el controlador y los procesos de Spark
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (StructType, StructField, IntegerType,
                               DoubleType, StringType)

BASE = Path(__file__).resolve().parent
RUTA_MEDICIONES = str(BASE / "datos_originales" / "mediciones_sensores_u3.csv")
RUTA_UBICACIONES = str(BASE / "datos_originales" / "ubicaciones_u3.csv")
DIR_RESULTADOS = BASE / "resultados"
DIR_RESULTADOS.mkdir(exist_ok=True)

# Registro de ejecución: todo lo que se imprime en pantalla también se guarda en
# registro_ejecucion_aa5.txt (se reescribe en cada ejecución).
RUTA_REGISTRO = BASE / "registro_ejecucion_aa5.txt"


class Registro:
    """Duplica la salida estándar en pantalla y en el archivo de registro."""

    def __init__(self, destino, ruta):
        self.destino = destino
        self.archivo = open(ruta, "w", encoding="utf-8")

    def write(self, texto):
        self.destino.write(texto)
        self.archivo.write(texto)

    def flush(self):
        self.destino.flush()
        self.archivo.flush()

    def __getattr__(self, nombre):
        return getattr(self.destino, nombre)


sys.stdout = Registro(sys.stdout, RUTA_REGISTRO)

spark = (SparkSession.builder
         .master("local[*]")                       # modo local
         .appName("AA5_Preparacion_Datos_Sensores")  # nombre identificable
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.sql.session.timeZone", "America/Guayaquil")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")            # reduce mensajes de Spark


def titulo(texto):
    print("\n" + "=" * 78)
    print(texto)
    print("=" * 78)


titulo("1. CONFIGURACIÓN")
print(f"Versión de Spark : {spark.version}")
print(f"Aplicación       : {spark.sparkContext.appName}")
print(f"Master           : {spark.sparkContext.master}")
print(f"Intérprete Python: {sys.executable}")

# ==========================================================================
# 2. CARGA DE DATOS (esquema explícito + modo PERMISSIVE)
# ==========================================================================
titulo("2. CARGA DE DATOS")

# fecha_medicion se carga como texto porque el archivo mezcla formatos;
# se normaliza más adelante en la sección de limpieza.
esquema_mediciones = StructType([
    StructField("id_registro", IntegerType(), True),
    StructField("id_sensor", StringType(), True),
    StructField("codigo_ubicacion", StringType(), True),
    StructField("fecha_medicion", StringType(), True),
    StructField("temperatura", DoubleType(), True),
    StructField("humedad", IntegerType(), True),
    StructField("unidad_temperatura", StringType(), True),
    StructField("estado_sensor", StringType(), True),
    # Columna donde PERMISSIVE guarda la línea completa si algún valor
    # no es compatible con el tipo definido (ej. "error" en temperatura)
    StructField("_registro_corrupto", StringType(), True),
])

esquema_ubicaciones = StructType([
    StructField("codigo_ubicacion", StringType(), True),
    StructField("nombre_ubicacion", StringType(), True),
    StructField("tipo_espacio", StringType(), True),
    StructField("ciudad", StringType(), True),
    StructField("temperatura_min_c", IntegerType(), True),
    StructField("temperatura_max_c", IntegerType(), True),
])

mediciones = (spark.read
              .option("header", True)
              .option("mode", "PERMISSIVE")
              .option("columnNameOfCorruptRecord", "_registro_corrupto")
              .schema(esquema_mediciones)
              .csv(RUTA_MEDICIONES)
              .cache())   # cache: necesario para consultar la columna corrupta

ubicaciones = (spark.read
               .option("header", True)
               .option("mode", "PERMISSIVE")
               .schema(esquema_ubicaciones)
               .csv(RUTA_UBICACIONES)
               .cache())

print("\nEsquema de mediciones:")
mediciones.printSchema()
print("Esquema de ubicaciones:")
ubicaciones.printSchema()

print("Muestra de mediciones (10 filas):")
mediciones.drop("_registro_corrupto").show(10, truncate=False)
print("Catálogo de ubicaciones:")
ubicaciones.show(truncate=False)

n_med = mediciones.count()
n_ubi = ubicaciones.count()
print(f"Mediciones : {n_med} filas x {len(mediciones.columns) - 1} columnas de datos")
print(f"Ubicaciones: {n_ubi} filas x {len(ubicaciones.columns)} columnas")

# Comprobación mínima exigida por la guía
assert n_med == 40, f"Se esperaban 40 mediciones y se cargaron {n_med}"
assert n_ubi == 5, f"Se esperaban 5 ubicaciones y se cargaron {n_ubi}"
print("Comprobación de carga: OK (40 mediciones, 5 ubicaciones)")

# ==========================================================================
# 3. PERFILADO Y DIAGNÓSTICO INICIAL
# ==========================================================================
titulo("3. PERFILADO Y DIAGNÓSTICO INICIAL")
datos = mediciones.drop("_registro_corrupto")
cols = datos.columns

# 3.1 Valores nulos o ausentes por columna (incluye cadenas vacías/espacios)
print("\n3.1 Valores ausentes por columna (nulos o texto vacío)")
ausentes = datos.select([
    F.sum(F.when(F.col(c).isNull() |
                 (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(c)
    for c in cols])
ausentes.show(truncate=False)

print("Registros con valor incompatible con el tipo (modo PERMISSIVE):")
mediciones.filter(F.col("_registro_corrupto").isNotNull()) \
    .select("id_registro", "_registro_corrupto").show(truncate=False)

print("Registros con algún valor ausente:")
cond_aus = F.lit(False)
for c in cols:
    cond_aus = cond_aus | F.col(c).isNull()
datos.filter(cond_aus).show(truncate=False)

# 3.2 Duplicados exactos
print("3.2 Duplicados exactos")
n_unicos = datos.dropDuplicates().count()
print(f"Registros originales        : {n_med}")
print(f"Después de dropDuplicates() : {n_unicos}")
print(f"Duplicados exactos          : {n_med - n_unicos}")
assert n_med - n_unicos == 2 and n_unicos == 38, "Control de duplicados distinto al esperado"
print("Registros que aparecen más de una vez:")
datos.groupBy(*cols).count().filter("count > 1").show(truncate=False)

# 3.3 Identificadores repetidos
print("3.3 Identificadores repetidos (id_registro)")
rep = datos.groupBy("id_registro").count().filter("count > 1")
rep.show()
print("Identificadores repetidos que NO son duplicados exactos:")
n_rep_no_exactos = (datos.dropDuplicates().groupBy("id_registro").count()
                    .filter("count > 1").count())
print(n_rep_no_exactos)
print("Identificadores faltantes en la secuencia 1..40:")
ids = [r[0] for r in datos.select("id_registro").distinct().collect()]
print(sorted(set(range(1, 41)) - set(ids)))

# 3.4 Frecuencia de categorías y valores distintos
print("3.4 Frecuencia de categorías (valores tal como llegan)")
for c in ["id_sensor", "codigo_ubicacion", "unidad_temperatura", "estado_sensor"]:
    print(f"\n-- {c} --")
    datos.groupBy(c).count().orderBy(F.desc("count"), c).show(30, truncate=False)

print("Cantidad de valores distintos por atributo (crudos vs normalizados):")
distintos = datos.select(
    F.countDistinct("id_sensor").alias("id_sensor_crudo"),
    F.countDistinct(F.upper(F.trim("id_sensor"))).alias("id_sensor_norm"),
    F.countDistinct("codigo_ubicacion").alias("codigo_crudo"),
    F.countDistinct(F.upper(F.trim("codigo_ubicacion"))).alias("codigo_norm"),
    F.countDistinct("estado_sensor").alias("estado_crudo"),
    F.countDistinct(F.lower(F.trim("estado_sensor"))).alias("estado_norm"),
    F.countDistinct("unidad_temperatura").alias("unidad"))
distintos.show(truncate=False)

# 3.5 Estadísticos de variables numéricas
print("3.5 Estadísticos de variables numéricas (valores originales)")
datos.select(
    F.min("temperatura").alias("temp_min"), F.max("temperatura").alias("temp_max"),
    F.round(F.avg("temperatura"), 2).alias("temp_prom"),
    F.min("humedad").alias("hum_min"), F.max("humedad").alias("hum_max"),
    F.round(F.avg("humedad"), 2).alias("hum_prom")).show()
med_t = datos.stat.approxQuantile("temperatura", [0.5], 0.01)[0]
med_h = datos.stat.approxQuantile("humedad", [0.5], 0.01)[0]
print(f"Mediana aproximada: temperatura={med_t}  humedad={med_h}")
print("Temperatura por unidad (el Fahrenheit distorsiona el promedio global):")
datos.groupBy("unidad_temperatura").agg(
    F.count("temperatura").alias("n"), F.min("temperatura").alias("min"),
    F.max("temperatura").alias("max"),
    F.round(F.avg("temperatura"), 2).alias("prom")).show()

# 3.6 Formatos distintos
print("3.6 Formatos distintos")
fecha_fmt = (F.when(F.col("fecha_medicion").rlike(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"), "yyyy-MM-dd HH:mm:ss")
             .when(F.col("fecha_medicion").rlike(r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}$"), "yyyy/MM/dd HH:mm:ss")
             .when(F.col("fecha_medicion").rlike(r"^\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2}$"), "dd-MM-yyyy HH:mm:ss")
             .otherwise("otro"))
print("Formatos de fecha:")
datos.groupBy(fecha_fmt.alias("formato_fecha")).count().show(truncate=False)

print("Fechas que cumplen el patrón pero no son fechas válidas (ej. mes 13):")
fecha_valida = F.coalesce(
    F.try_to_timestamp("fecha_medicion", F.lit("yyyy-MM-dd HH:mm:ss")),
    F.try_to_timestamp("fecha_medicion", F.lit("yyyy/MM/dd HH:mm:ss")),
    F.try_to_timestamp("fecha_medicion", F.lit("dd-MM-yyyy HH:mm:ss")))
datos.filter(fecha_valida.isNull()).select("id_registro", "fecha_medicion").show(truncate=False)

print("Códigos de ubicación con espacios o mayúsculas/minúsculas inconsistentes:")
datos.filter((F.col("codigo_ubicacion") != F.upper(F.trim("codigo_ubicacion")))) \
    .select("id_registro", F.concat(F.lit("["), "codigo_ubicacion", F.lit("]")).alias("codigo")) \
    .show(truncate=False)

print("Identificadores de sensor con formato inconsistente:")
datos.filter(F.col("id_sensor").isNotNull() &
             (F.col("id_sensor") != F.lower(F.trim("id_sensor")))) \
    .select("id_registro", F.concat(F.lit("["), "id_sensor", F.lit("]")).alias("id_sensor")) \
    .show(truncate=False)

print("Estados con formato inconsistente:")
datos.filter(F.col("estado_sensor") != F.lower(F.trim("estado_sensor"))) \
    .select("id_registro", "estado_sensor").show(truncate=False)

# 3.7 Claves sin correspondencia en el catálogo
print("3.7 Códigos de ubicación que no constan en el catálogo (tras normalizar)")
cat = ubicaciones.select(F.upper(F.trim("codigo_ubicacion")).alias("codigo_norm"))
sin_corr = (datos.withColumn("codigo_norm", F.upper(F.trim("codigo_ubicacion")))
            .join(cat, "codigo_norm", "left_anti"))
sin_corr.select("id_registro", "codigo_ubicacion", "id_sensor").show(truncate=False)

# 3.8 Valores fuera de rango
print("3.8 Temperaturas y humedad fuera de rango")
# Para el perfilado se convierte provisionalmente a °C solo para evaluar;
# la transformación definitiva se hace en la sección de limpieza.
prov = (datos.withColumn("codigo_norm", F.upper(F.trim("codigo_ubicacion")))
        .join(ubicaciones.withColumn("codigo_norm", F.upper(F.trim("codigo_ubicacion")))
              .select("codigo_norm", "temperatura_min_c", "temperatura_max_c"),
              "codigo_norm", "left")
        .withColumn("temp_c_prov",
                    F.when(F.upper(F.trim("unidad_temperatura")) == "F",
                           F.round((F.col("temperatura") - 32) * 5 / 9, 2))
                     .otherwise(F.col("temperatura"))))
print("Humedad fuera de 0-100 %:")
datos.filter((F.col("humedad") < 0) | (F.col("humedad") > 100)) \
    .select("id_registro", "id_sensor", "humedad").show(truncate=False)
print("Temperatura fuera de rango físico plausible (-20 a 60 °C, ya en °C):")
prov.filter((F.col("temp_c_prov") < -20) | (F.col("temp_c_prov") > 60)) \
    .select("id_registro", "id_sensor", "codigo_ubicacion", "temperatura",
            "unidad_temperatura", "temp_c_prov").show(truncate=False)
print("Temperatura fuera del rango del catálogo de su ubicación (°C):")
prov.filter(F.col("temperatura_min_c").isNotNull() &
            ((F.col("temp_c_prov") < F.col("temperatura_min_c")) |
             (F.col("temp_c_prov") > F.col("temperatura_max_c")))) \
    .select("id_registro", "codigo_norm", "temp_c_prov",
            "temperatura_min_c", "temperatura_max_c").show(truncate=False)

print("Registros por estado de sensor distinto de 'activo' (tras normalizar):")
datos.filter(F.lower(F.trim("estado_sensor")) != "activo") \
    .select("id_registro", "id_sensor", "estado_sensor").show(truncate=False)

# ==========================================================================
# 4. DEFINICIÓN DE REGLAS DE PREPARACIÓN
# ==========================================================================
titulo("4. DEFINICIÓN DE REGLAS DE PREPARACIÓN")

# (problema, regla, operación PySpark, justificación)
REGLAS = [
    ("Duplicados exactos (ids 10 y 21)",
     "Conservar una sola aparición de cada registro idéntico",
     "dropDuplicates()",
     "Una copia idéntica no aporta información y duplicaría la medición en los indicadores"),
    ("Ids repetidos no idénticos",
     "Marcar para revisión (no se eliminan)",
     "groupBy('id_registro').count()",
     "Dos versiones distintas del mismo id no permiten saber cuál es la correcta; en este dataset no existen"),
    ("Mayúsculas y espacios en id_sensor, código, estado y unidad",
     "id_sensor y estado en minúsculas, código y unidad en mayúsculas, sin espacios laterales",
     "trim(), lower(), upper()",
     "Es un cambio de formato sin pérdida de información; evita que 'SENSOR_01' y 'sensor_01' cuenten como sensores distintos"),
    ("Fechas en formatos distintos",
     "Convertir a timestamp probando tres formatos; si ninguno es válido, dejar nulo y marcar para revisión",
     "try_to_timestamp() + coalesce()",
     "Un formato reconocible se corrige con seguridad; una fecha inexistente (mes 13) no se adivina"),
    ("Temperatura en Fahrenheit",
     "°C = (°F - 32) x 5/9, redondeado a 2 decimales; se conserva el valor original",
     "when(unidad == 'F', ...)",
     "Las unidades deben ser comparables; la fórmula es exacta y reversible"),
    ("Temperatura ausente o no numérica",
     "No imputar; dejar nulo y marcar para revisión",
     "isNull() + _registro_corrupto",
     "Con una sola medición por sensor y hora no hay evidencia para estimar el valor; inventarlo sesgaría los promedios"),
    ("Humedad ausente",
     "No imputar; marcar para revisión",
     "isNull()",
     "Mismo criterio que la temperatura"),
    ("Humedad fuera de 0-100 %",
     "Conservar el valor original y marcar para revisión",
     "when(humedad < 0 | humedad > 100)",
     "Es físicamente imposible, pero no se sabe cuál era el valor real"),
    ("Temperatura fuera del rango de su ubicación",
     "Conservar el valor y marcar para revisión",
     "comparación con temperatura_min_c / temperatura_max_c",
     "Puede ser falla del sensor o una condición real; solo una revisión humana lo decide"),
    ("id_sensor ausente",
     "No asignar un sensor; marcar para revisión",
     "isNull()",
     "Aunque la ubicación sugiera un sensor, no hay evidencia suficiente para atribuirlo"),
    ("Código de ubicación sin correspondencia (XXX99)",
     "Conservar el registro y marcar para revisión",
     "left join + isNull sobre el catálogo",
     "No se corrige un código desconocido; se evita perder la medición"),
    ("Sensor inactivo o en mantenimiento",
     "Conservar y marcar para revisión",
     "estado_sensor != 'activo'",
     "Una lectura de un sensor fuera de servicio puede no ser confiable"),
]
print(f"{'Problema':<55} | Regla")
print("-" * 120)
for p, r, _, _ in REGLAS:
    print(f"{p:<55} | {r}")

# ==========================================================================
# 5. LIMPIEZA Y TRANSFORMACIÓN
# ==========================================================================
titulo("5. LIMPIEZA Y TRANSFORMACIÓN")

recibidos = mediciones.count()

# 5.1 Eliminación de duplicados exactos
sin_dup = mediciones.dropDuplicates(cols)
tras_dedup = sin_dup.count()
duplicados = recibidos - tras_dedup

# 5.2 Estandarización de identificadores y códigos; conservación del original
est = (sin_dup
       .withColumn("temperatura_original", F.col("temperatura"))
       .withColumn("unidad_original", F.col("unidad_temperatura"))
       .withColumn("id_sensor", F.lower(F.trim("id_sensor")))
       .withColumn("codigo_ubicacion", F.upper(F.trim("codigo_ubicacion")))
       .withColumn("estado_sensor", F.lower(F.trim("estado_sensor")))
       .withColumn("unidad_temperatura", F.upper(F.trim("unidad_temperatura"))))

# 5.3 Normalización de fechas (tres formatos conocidos; inválidas -> nulo)
est = est.withColumn("fecha_medicion_texto", F.col("fecha_medicion")).withColumn(
    "fecha_medicion",
    F.coalesce(
        F.try_to_timestamp("fecha_medicion_texto", F.lit("yyyy-MM-dd HH:mm:ss")),
        F.try_to_timestamp("fecha_medicion_texto", F.lit("yyyy/MM/dd HH:mm:ss")),
        F.try_to_timestamp("fecha_medicion_texto", F.lit("dd-MM-yyyy HH:mm:ss"))))

# 5.4 Conversión de Fahrenheit a Celsius
est = est.withColumn(
    "temperatura_c",
    F.when(F.col("unidad_temperatura") == "F",
           F.round((F.col("temperatura") - 32) * 5 / 9, 2))
     .otherwise(F.round(F.col("temperatura"), 2))).drop("temperatura", "unidad_temperatura")

# 5.5 Rangos del catálogo para validar temperatura (la integración completa
#     con nombre y tipo de ubicación se realiza en la sección 6)
rangos = ubicaciones.select(
    F.upper(F.trim("codigo_ubicacion")).alias("codigo_ubicacion"),
    F.col("temperatura_min_c").alias("t_min"), F.col("temperatura_max_c").alias("t_max"))
est = est.join(F.broadcast(rangos), "codigo_ubicacion", "left")

# 5.6 Validaciones: cada regla produce un motivo de revisión o nulo
motivos = F.array(
    F.when(F.col("id_sensor").isNull(), F.lit("id_sensor ausente")),
    F.when(F.col("t_min").isNull(), F.lit("código de ubicación sin correspondencia en el catálogo")),
    F.when(F.col("fecha_medicion").isNull(), F.lit("fecha inválida")),
    F.when(F.col("temperatura_c").isNull() & F.col("_registro_corrupto").isNotNull(),
           F.lit("temperatura no numérica")),
    F.when(F.col("temperatura_c").isNull() & F.col("_registro_corrupto").isNull(),
           F.lit("temperatura ausente")),
    F.when(F.col("temperatura_c").isNotNull() & F.col("t_min").isNotNull() &
           ((F.col("temperatura_c") < F.col("t_min")) | (F.col("temperatura_c") > F.col("t_max"))),
           F.lit("temperatura fuera del rango de la ubicación")),
    F.when(F.col("humedad").isNull(), F.lit("humedad ausente")),
    F.when((F.col("humedad") < 0) | (F.col("humedad") > 100),
           F.lit("humedad fuera de 0-100 %")),
    F.when(F.col("estado_sensor") != "activo", F.concat(F.lit("sensor "), F.col("estado_sensor"))),
)
preparado = (est.withColumn("lista_motivos", F.array_compact(motivos))
             .withColumn("requiere_revision", F.size("lista_motivos") > 0)
             .withColumn("motivo_revision", F.concat_ws("; ", "lista_motivos"))
             .select("id_registro", "id_sensor", "codigo_ubicacion", "fecha_medicion",
                     "temperatura_c", "humedad", "estado_sensor",
                     "temperatura_original", "unidad_original",
                     "requiere_revision", "motivo_revision", "lista_motivos")
             .orderBy("id_registro")
             .cache())

utilizables = preparado.filter(~F.col("requiere_revision"))
en_revision = preparado.filter(F.col("requiere_revision"))
n_util, n_rev = utilizables.count(), en_revision.count()

print("\nDataset preparado completo (todas las columnas relevantes):")
preparado.drop("lista_motivos").show(45, truncate=False)

print("Conversión de Fahrenheit a Celsius (comprobación):")
preparado.filter(F.col("unidad_original").rlike("(?i)^\\s*F\\s*$")) \
    .select("id_registro", "temperatura_original", "temperatura_c").show()

print("Registros que requieren revisión y su motivo:")
en_revision.select("id_registro", "id_sensor", "codigo_ubicacion",
                   "temperatura_c", "humedad", "motivo_revision").show(30, truncate=False)

print("Resumen de los principales problemas encontrados (un registro puede tener varios):")
(preparado.select(F.explode("lista_motivos").alias("motivo"))
 .groupBy("motivo").count().orderBy(F.desc("count"), "motivo").show(truncate=False))

titulo("RESUMEN DE LA PREPARACIÓN")
print(f"Registros recibidos                          : {recibidos}")
print(f"Duplicados exactos identificados             : {duplicados}")
print(f"Registros tras eliminar duplicados exactos   : {tras_dedup}")
print(f"Registros que cumplen las reglas (utilizables): {n_util}")
print(f"Registros que requieren revisión             : {n_rev}")
assert n_util + n_rev == tras_dedup, "Los registros clasificados no cuadran con los conservados"
print(f"Conciliación: {recibidos} recibidos - {duplicados} duplicados = {tras_dedup} "
      f"conservados = {n_util} utilizables + {n_rev} en revisión")

# ==========================================================================
# 6. INTEGRACIÓN Y ENRIQUECIMIENTO
# ==========================================================================
titulo("6. INTEGRACIÓN Y ENRIQUECIMIENTO")

# 6.1 Estandarización de la clave en el catálogo (el dataset preparado ya la tiene)
catalogo = (ubicaciones
            .withColumn("codigo_ubicacion", F.upper(F.trim("codigo_ubicacion")))
            .select("codigo_ubicacion", "nombre_ubicacion", "tipo_espacio", "ciudad",
                    "temperatura_min_c", "temperatura_max_c"))

# 6.2 Compatibilidad de claves
n_cat = catalogo.count()
n_cat_dist = catalogo.select("codigo_ubicacion").distinct().count()
print(f"Catálogo: {n_cat} filas, {n_cat_dist} códigos distintos -> "
      f"{'clave única (no duplica filas al unir)' if n_cat == n_cat_dist else 'CLAVE DUPLICADA'}")
assert n_cat == n_cat_dist, "El catálogo tiene códigos repetidos: la unión duplicaría registros"

claves_med = preparado.select("codigo_ubicacion").distinct().orderBy("codigo_ubicacion")
print("Códigos distintos en las mediciones (ya estandarizados):",
      [r[0] for r in claves_med.collect()])
print("Códigos del catálogo:", [r[0] for r in catalogo.select("codigo_ubicacion").orderBy("codigo_ubicacion").collect()])

# Efecto de estandarizar antes de unir: coincidencias con la clave cruda vs normalizada
crudo_sin_match = (sin_dup.join(ubicaciones.select("codigo_ubicacion"), "codigo_ubicacion", "left_anti")
                   .count())

# 6.3 Unión: LEFT JOIN desde las mediciones.
#     Justificación: se conservan todas las mediciones; las que no tienen
#     ubicación (XXX99) quedan identificadas en lugar de perderse (un inner
#     join las eliminaría en silencio).
integrado = (preparado.join(catalogo, "codigo_ubicacion", "left")
             .select("id_registro", "id_sensor", "codigo_ubicacion", "nombre_ubicacion",
                     "tipo_espacio", "ciudad", "fecha_medicion", "temperatura_c", "humedad",
                     "estado_sensor", "temperatura_min_c", "temperatura_max_c",
                     "temperatura_original", "unidad_original",
                     "requiere_revision", "motivo_revision", "lista_motivos")
             .orderBy("id_registro")
             .cache())

n_int = integrado.count()
n_int_ids = integrado.select("id_registro").distinct().count()
n_sin_corr = integrado.filter(F.col("nombre_ubicacion").isNull()).count()
n_con_corr = integrado.filter(F.col("nombre_ubicacion").isNotNull()).count()

# 6.4 Comprobaciones de integridad de la unión
assert n_int == tras_dedup, "La unión cambió el número de registros"
assert n_int_ids == n_int, "La unión generó id_registro repetidos"
print(f"\nComprobación: registros antes de unir = {tras_dedup}, después = {n_int}, "
      f"ids distintos = {n_int_ids} -> sin duplicaciones ni pérdidas")

print("\nRegistros sin correspondencia en el catálogo:")
integrado.filter(F.col("nombre_ubicacion").isNull()) \
    .select("id_registro", "id_sensor", "codigo_ubicacion", "motivo_revision").show(truncate=False)

print("Registros integrados por ubicación:")
(integrado.groupBy("codigo_ubicacion", "nombre_ubicacion", "tipo_espacio")
 .count().orderBy("codigo_ubicacion").show(truncate=False))

# 6.5 Tabla de conciliación
titulo("CONCILIACIÓN DE LA INTEGRACIÓN")
filas_conc = [
    ("Registros del dataset preparado", tras_dedup, n_int, n_int - tras_dedup,
     "Sin pérdidas ni duplicaciones: el left join conserva todas las mediciones"),
    ("Registros integrados (con ubicación)", tras_dedup, n_con_corr, n_con_corr - tras_dedup,
     "Un registro (XXX99) no encontró ubicación; el resto quedó enriquecido con nombre y tipo"),
    ("Registros sin correspondencia", crudo_sin_match, n_sin_corr, n_sin_corr - crudo_sin_match,
     "Con la clave cruda fallaban 3 (lab01, ' BOD01 ' y XXX99); estandarizar corrigió 2 y queda XXX99"),
]
conciliacion = spark.createDataFrame(
    filas_conc, ["control", "cantidad_antes", "cantidad_despues", "diferencia", "interpretacion"])
conciliacion.show(truncate=False)

print("Muestra del dataset integrado (primeros 12 registros):")
integrado.select("id_registro", "id_sensor", "codigo_ubicacion", "nombre_ubicacion",
                 "tipo_espacio", "fecha_medicion", "temperatura_c", "humedad",
                 "requiere_revision").show(12, truncate=False)

# ==========================================================================
# 7. EVALUACIÓN COMPARATIVA DE LA CALIDAD
# ==========================================================================
from pyspark.sql.window import Window

titulo("7. EVALUACIÓN COMPARATIVA DE LA CALIDAD")
print("Indicador (%) = registros que cumplen la regla / registros evaluados x 100\n")

FMT_ESTANDAR = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"


def porcentaje(df, condicion):
    """Devuelve (cumplen, evaluados, porcentaje) para una condición booleana."""
    r = df.agg(F.sum(F.when(condicion, 1).otherwise(0)).alias("ok"),
               F.count(F.lit(1)).alias("n")).first()
    ok, n = int(r["ok"]), int(r["n"])
    return ok, n, round(100.0 * ok / n, 2)


# --- Estado INICIAL: datos tal como llegaron (40 registros, sin tratar) ---
inicial = (mediciones.drop("_registro_corrupto")
           .join(ubicaciones.select("codigo_ubicacion", "temperatura_min_c", "temperatura_max_c"),
                 "codigo_ubicacion", "left")   # clave cruda, sin estandarizar
           .withColumn("_veces_id", F.count("*").over(Window.partitionBy("id_registro"))))

# --- Estado FINAL: dataset preparado e integrado (38 registros) ---
final = integrado

# Completitud: id_sensor, temperatura y humedad presentes
comp_i = porcentaje(inicial, F.col("id_sensor").isNotNull() &
                    F.col("temperatura").isNotNull() & F.col("humedad").isNotNull())
comp_f = porcentaje(final, F.col("id_sensor").isNotNull() &
                    F.col("temperatura_c").isNotNull() & F.col("humedad").isNotNull())

# Validez: temperatura dentro del rango de su ubicación, humedad 0-100,
#          fecha válida y ubicación existente en el catálogo
val_i = porcentaje(inicial,
    F.coalesce(
        F.col("temperatura").between(F.col("temperatura_min_c"), F.col("temperatura_max_c")) &
        F.col("humedad").between(0, 100) &
        F.col("fecha_medicion").rlike(FMT_ESTANDAR) &
        F.try_to_timestamp("fecha_medicion", F.lit("yyyy-MM-dd HH:mm:ss")).isNotNull() &
        F.col("temperatura_min_c").isNotNull(), F.lit(False)))
val_f = porcentaje(final,
    F.coalesce(
        F.col("temperatura_c").between(F.col("temperatura_min_c"), F.col("temperatura_max_c")) &
        F.col("humedad").between(0, 100) &
        F.col("fecha_medicion").isNotNull() &
        F.col("nombre_ubicacion").isNotNull(), F.lit(False)))

# Unicidad: el id_registro aparece una sola vez
uni_i = porcentaje(inicial, F.col("_veces_id") == 1)
uni_f = porcentaje(final.withColumn("_veces_id", F.count("*").over(Window.partitionBy("id_registro"))),
                   F.col("_veces_id") == 1)

# Consistencia: formatos uniformes (sensor en minúsculas, código en mayúsculas,
#               estado en minúsculas, fecha estándar y temperatura en °C)
con_i = porcentaje(inicial,
    (F.col("id_sensor").isNull() | (F.col("id_sensor") == F.lower(F.trim("id_sensor")))) &
    (F.col("codigo_ubicacion") == F.upper(F.trim("codigo_ubicacion"))) &
    (F.col("estado_sensor") == F.lower(F.trim("estado_sensor"))) &
    F.col("fecha_medicion").rlike(FMT_ESTANDAR) &
    (F.col("unidad_temperatura") == "C"))
# En el dataset final la fecha es timestamp (formato único) y la unidad es °C:
# se verifica además que ningún registro en °F conserve su valor sin convertir.
con_f = porcentaje(final,
    (F.col("id_sensor").isNull() | (F.col("id_sensor") == F.lower(F.trim("id_sensor")))) &
    (F.col("codigo_ubicacion") == F.upper(F.trim("codigo_ubicacion"))) &
    (F.col("estado_sensor") == F.lower(F.trim("estado_sensor"))) &
    ~((F.upper(F.trim("unidad_original")) == "F") &
      (F.col("temperatura_c") == F.col("temperatura_original"))))

REGLAS_CALIDAD = {
    "Completitud": "id_sensor, temperatura y humedad no nulos",
    "Validez": "temperatura en rango de la ubicación, humedad 0-100, fecha válida, ubicación en catálogo",
    "Unicidad": "id_registro aparece una sola vez",
    "Consistencia": "formatos uniformes de sensor, código, estado, fecha y unidad (°C)",
}
resultados_calidad = [("Completitud", comp_i, comp_f), ("Validez", val_i, val_f),
                      ("Unicidad", uni_i, uni_f), ("Consistencia", con_i, con_f)]

filas_calidad = []
for dim, i, f in resultados_calidad:
    filas_calidad.append((dim, REGLAS_CALIDAD[dim], i[0], i[1], i[2], f[0], f[1], f[2],
                          round(f[2] - i[2], 2)))
indicadores = spark.createDataFrame(
    filas_calidad,
    ["dimension", "regla_evaluada", "cumplen_inicial", "evaluados_inicial", "resultado_inicial_pct",
     "cumplen_final", "evaluados_final", "resultado_final_pct", "variacion_pp"])
indicadores.select("dimension", "cumplen_inicial", "evaluados_inicial", "resultado_inicial_pct",
                   "cumplen_final", "evaluados_final", "resultado_final_pct",
                   "variacion_pp").show(truncate=False)

# Aptitud global para el análisis posterior
apt = porcentaje(final, ~F.col("requiere_revision"))
print(f"Registros utilizables sin ninguna observación: {apt[0]} de {apt[1]} ({apt[2]} %)")
print(f"Registros que deben revisarse o excluirse temporalmente: {apt[1] - apt[0]}")

# ==========================================================================
# 8. GENERACIÓN Y ALMACENAMIENTO DE RESULTADOS
# ==========================================================================
import csv
import shutil
from datetime import datetime

titulo("8. ALMACENAMIENTO DE RESULTADOS")

# Repetibilidad: mode("overwrite") reemplaza el resultado anterior en cada
# ejecución, y los CSV se escriben en una carpeta temporal que se elimina,
# por lo que ejecutar el script varias veces no acumula ni duplica registros.
RUTA_PARQUET = DIR_RESULTADOS / "datos_preparados_aa5"
RUTA_PRINCIPAL_CSV = DIR_RESULTADOS / "datos_preparados_aa5.csv"
AVISO_HADOOP = ("Aviso: Spark no pudo escribir con Hadoop en este equipo (en Windows falta "
                "winutils/HADOOP_HOME); se usa la escritura alternativa con el módulo csv de Python.")
usa_alternativa = False


def csv_con_python(df, destino):
    """Alternativa sin Hadoop: escribe el DataFrame como CSV con el módulo csv de Python."""
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(df.columns)
        for fila in df.collect():
            valores = []
            for v in fila:
                if v is None:
                    valores.append("")
                elif isinstance(v, bool):
                    valores.append("true" if v else "false")
                elif isinstance(v, datetime):
                    valores.append(v.strftime("%Y-%m-%d %H:%M:%S"))
                else:
                    valores.append(v)
            w.writerow(valores)


def guardar_csv(df, nombre):
    """Guarda un DataFrame como un único archivo CSV con nombre fijo (Spark; si falla, Python)."""
    global usa_alternativa
    tmp = DIR_RESULTADOS / f"_tmp_{nombre}"
    destino = DIR_RESULTADOS / f"{nombre}.csv"
    if destino.exists():
        destino.unlink()
    try:
        (df.coalesce(1).write.mode("overwrite")
           .option("header", True).option("encoding", "UTF-8")
           .option("timestampFormat", "yyyy-MM-dd HH:mm:ss").csv(str(tmp)))
        parte = next(tmp.glob("part-*.csv"))
        shutil.move(str(parte), str(destino))
    except Exception:
        usa_alternativa = True
        csv_con_python(df, destino)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return destino


columnas_salida = ["id_registro", "id_sensor", "codigo_ubicacion", "nombre_ubicacion",
                   "tipo_espacio", "ciudad", "fecha_medicion", "temperatura_c", "humedad",
                   "estado_sensor", "temperatura_min_c", "temperatura_max_c",
                   "temperatura_original", "unidad_original",
                   "requiere_revision", "motivo_revision"]
final_out = integrado.select(*columnas_salida)

# 8.1 Conjunto principal preparado e integrado: Parquet con Spark.
#     Si el equipo no puede escribir con Hadoop (Windows sin winutils), se guarda como CSV.
shutil.rmtree(RUTA_PARQUET, ignore_errors=True)
if RUTA_PRINCIPAL_CSV.exists():
    RUTA_PRINCIPAL_CSV.unlink()
try:
    final_out.write.mode("overwrite").parquet(str(RUTA_PARQUET))
    RUTA_PRINCIPAL, FORMATO_PRINCIPAL = RUTA_PARQUET, "Parquet"
except Exception:
    usa_alternativa = True
    shutil.rmtree(RUTA_PARQUET, ignore_errors=True)
    csv_con_python(final_out, RUTA_PRINCIPAL_CSV)
    RUTA_PRINCIPAL, FORMATO_PRINCIPAL = RUTA_PRINCIPAL_CSV, "CSV"

# 8.2 Registros que requieren revisión
rev_out = final_out.filter(F.col("requiere_revision")).orderBy("id_registro")
f_rev = guardar_csv(rev_out, "registros_revision_aa5")

# 8.3 Indicadores de calidad
f_ind = guardar_csv(indicadores, "indicadores_calidad_aa5")

# 8.4 Documentación del proceso: reglas aplicadas y conciliación
reglas_df = spark.createDataFrame(REGLAS, ["problema", "regla", "operacion_pyspark", "justificacion"])
f_reg = guardar_csv(reglas_df, "reglas_preparacion_aa5")
f_con = guardar_csv(conciliacion, "conciliacion_integracion_aa5")
if usa_alternativa:
    print(AVISO_HADOOP)

# 8.5 Verificación: se vuelve a leer lo guardado y se contrasta con lo esperado
if FORMATO_PRINCIPAL == "Parquet":
    leido = spark.read.parquet(str(RUTA_PRINCIPAL))
    n_leido_rev = leido.filter("requiere_revision").count()
    n_leido_ok = leido.filter(~F.col("requiere_revision")).count()
else:
    leido = spark.read.option("header", True).csv(str(RUTA_PRINCIPAL))
    n_leido_rev = leido.filter(F.col("requiere_revision") == "true").count()
    n_leido_ok = leido.filter(F.col("requiere_revision") == "false").count()
n_leido = leido.count()
assert n_leido == tras_dedup, "El archivo guardado no coincide con los registros conservados"
assert n_leido_rev == n_rev and n_leido_ok == n_util
print(f"Verificación de lo guardado: OK (se releyó el {FORMATO_PRINCIPAL} y coincide con el dataset integrado)")

# ==========================================================================
# MENSAJE FINAL
# ==========================================================================
titulo("EJECUCIÓN TERMINADA CORRECTAMENTE")
print("Archivos generados en:", DIR_RESULTADOS)
print(f"  - {RUTA_PRINCIPAL.name} ({FORMATO_PRINCIPAL}) : {n_leido} registros")
print(f"  - registros_revision_aa5.csv               : {n_leido_rev} registros")
print(f"  - indicadores_calidad_aa5.csv              : 4 dimensiones")
print(f"  - reglas_preparacion_aa5.csv               : {len(REGLAS)} reglas")
print(f"  - conciliacion_integracion_aa5.csv         : 3 controles")
print("\nCantidades finales:")
print(f"  Recibidos={recibidos} | Duplicados exactos={duplicados} | Conservados={tras_dedup}")
print(f"  Utilizables={n_util} | Requieren revisión={n_rev}")
print(f"  Integrados con ubicación={n_con_corr} | Sin correspondencia={n_sin_corr}")
print("\nConciliación:")
print(f"  {recibidos} recibidos - {duplicados} duplicados = {tras_dedup} conservados "
      f"= {n_util} utilizables + {n_rev} en revisión")
print("\nArchivo para la Actividad Autónoma 6:")
print(f"  {RUTA_PRINCIPAL}  (filtrar requiere_revision = false para el análisis)")

spark.stop()
sys.stdout.flush()
