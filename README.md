# Nubosidad, lluvia y plantas solares de Colombia: análisis geoespacial

Trabajo del curso **Análisis Geoespacial** (Universidad Nacional de Colombia, sede Medellín, semestre 2026-2), con el profesor Edier Vicente Aristizábal Giraldo.

**Autor:** David Moreno Yepes

## Pregunta

¿Cuánto explican la nubosidad y la precipitación el factor de planta de las plantas solares fotovoltaicas de Colombia, entre plantas y entre meses, y cambia esa relación de una región a otra?

## Resultados principales

- **Entre plantas**, el clima medio explica cerca del 20 % de las diferencias en el factor de planta, y la mayor parte de ese 20 % viene de la radiación. La nubosidad y la lluvia juntas aportan cerca del 7 %. Lo que el clima no explica es propio de cada sitio. Los residuos no tienen autocorrelación espacial (I de Moran = −0,008, p = 0,45), la pepita es el 90 % de la meseta y el rango del campo SPDE es de solo 24 km.
- **Entre meses**, las anomalías de nubosidad y de lluvia frente a lo normal de cada planta explican juntas el 21 % de la variación, casi en partes iguales. Una desviación estándar más de nubosidad multiplica por 2,0 las *odds* de un mes de bajo rendimiento, y una más de lluvia, por 1,5.
- **Entre regiones** la relación cambia (prueba de interacción, p = 0,013):
  - en el Caribe y la región Andina pesa la nubosidad (OR 2,31 y 2,53);
  - en los Llanos pesa la lluvia (OR 2,45).
- Las plantas están **agrupadas** en el Caribe y en los valles del Magdalena y el Cauca (razón varianza/media de los cuadrantes = 7,4). Los meses malos tienen estructura espacial entre municipios: el modelo ICAR tiene un DIC de 199, frente a 224 sin efecto espacial.

## Datos

- 74 plantas y 1 929 plantas-mes entre 2019 y 2025, con la energía y la capacidad de XM.
- Nubosidad de EarthEnv/MODIS (1 km), precipitación de CHIRPS v2.0 (0,05°) y radiación y régimen de lluvias del IDEAM.
- Límites de municipios y departamentos de geoBoundaries.

Las fuentes, resoluciones y periodos están en [`datos/README.md`](datos/README.md).

## Métodos

Los métodos siguen el orden de los capítulos del curso:

- patrones de puntos (KDE, cuadrantes, funciones F y G de Ripley);
- GLM (logit, binomial negativa);
- coropletas;
- matrices espaciales y autocorrelación (Moran, LISA);
- clústeres y regionalización;
- regresión espacial (SAR, SEM, SLX, SDM);
- modelos CAR y jerárquicos en R-INLA;
- GWR y MGWR;
- kriging;
- procesos gaussianos;
- campo de Matérn con INLA-SPDE.

## Estructura del repositorio

```
Notebooks/          cuadernos de Python (00 a 18), scripts de R-INLA (carpeta R/) y funciones auxiliares
datos/              datos de entrada (ver datos/README.md)
resultados/         tablas intermedias que generan los cuadernos y leen los scripts de R
Presentaciones/     diapositivas de la exposición
Articulo final/     artículo en Word
```

## Cómo correrlo

1. Instalar Python con Anaconda y las librerías espaciales:

   ```
   pip install statsmodels libpysal esda spreg mgwr mapclassify pointpats spopt pykrige scikit-gstat geopandas shapely
   ```

2. Correr los cuadernos de `Notebooks/` en orden, desde el 00. Cada uno usa lo que guardó el anterior. Los cuadernos leen los datos en `../datos` y guardan en `../resultados`, así que `datos/` y `resultados/` deben quedar al lado de la carpeta de los cuadernos.
3. Para los modelos CAR, jerárquicos y SPDE, correr en R los scripts de `Notebooks/R/`. Empezar por `00_instalar_paquetes.R`, que instala R-INLA.

El detalle de cada cuaderno y de las librerías que usa está en el `README.md` de la carpeta de los cuadernos.

## Archivos que no están en el repositorio

- `datos/procesados/municipios.gpkg` (78 MB) supera el límite de GitHub para archivos subidos por la web. Se descarga de [geoBoundaries](https://www.geoboundaries.org) (Colombia, nivel ADM2).
- `resultados/analisis_espacial/datos/modelos_gp.pkl` (29 MB) lo genera el cuaderno 07.
