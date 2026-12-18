"""Seguimiento de clustering físico. El registro nunca ajusta un estimador."""
from dataclasses import dataclass
from decimal import Decimal
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import math
import platform
import re
import time

import joblib
import numpy as np
import pandas as pd

from Ventas.Fase1_PropUsadas.scripts.almacenamiento_mlflow import (
    SesionTemporal, registrar_archivos,
)
from Ventas.Fase2_PropUsadas.registro_experimentos import (
    conectar, git, json_bytes, sha, valor_parametro,
)

EXPERIMENTO = "Clust_Fase3_Fisico_Validacion"
RAIZ = Path(__file__).resolve().parents[2]
METRICAS = {"cluster_mayor_pct", "clusters_menores_1pct",
            "n_observaciones", "agrupadas", "agrupadas_pct", "wcss", "wcss_medio",
            "ari_media", "ari_std", "ari_agrupadas_media", "ari_agrupadas_std",
            "separacion_minima", "diametro_maximo", "silhouette", "dunn", "davies_bouldin", "calinski_harabasz",
            "estabilidad", "inercia", "n_clusters", "sin_agrupar", "sin_agrupar_pct"}


def verificar_conexion():
    """Comprueba el acceso sin crear experimentos ni ejecuciones."""
    return conectar(RAIZ)


@dataclass
class Entrada:
    X: pd.DataFrame
    parametros: dict
    preprocesamiento: dict


def preparar(escalado, escaladores, grupos, *, variables=None, n_pc=0,
             proyeccion=None, pca=None):
    """Selecciona columnas ya transformadas, sin reajustar escaladores ni PCA."""
    mapa = {nombre: [nombre] for nombre in escaladores}
    mapa.update(grupos)
    if not isinstance(n_pc, int) or not 0 <= n_pc <= escalado.shape[1]:
        raise ValueError("Cantidad de componentes inválida.")
    if n_pc and variables is not None:
        raise ValueError("El PCA completo se calculó sobre todas las variables.")
    usadas = list(mapa if variables is None else variables)
    if not usadas or len(set(usadas)) != len(usadas) or not set(usadas) <= mapa.keys():
        raise ValueError("Revisar nombres de variables físicas y duplicados.")
    columnas = [col for v in usadas for col in mapa[v]]
    seleccion = escalado.loc[:, columnas]
    ajustes = {v: escaladores[v] for v in usadas if v in escaladores}
    params = dict(n_observaciones=len(seleccion), n_variables_originales=len(usadas),
                  n_columnas_ohe=len(columnas), variables=usadas, columnas_ohe=columnas,
                  escaladores={v: type(ajustes[v]).__name__ if v in ajustes else "dummy"
                               for v in usadas}, n_pc=n_pc)
    X = seleccion
    if n_pc:
        if (list(pca.feature_names_in_) != columnas or
                not proyeccion.index.equals(seleccion.index)):
            raise ValueError("El PCA no coincide con las columnas o el índice de Train.")
        X = proyeccion.loc[:, [f"PC{i+1}" for i in range(n_pc)]]
        params["varianza_acumulada_pct"] = 100 * pca.explained_variance_ratio_[:n_pc].sum()
    params["n_dimensiones"] = X.shape[1]
    params["matriz_sha256"] = sha(pd.util.hash_pandas_object(X, index=True).values.tobytes())
    return Entrada(X, params, dict(escaladores=ajustes, columnas_ohe=columnas,
                                   pca=pca if n_pc else None, n_pc=n_pc))


def codigo_eps(valor):
    if not math.isfinite(valor) or valor <= 0:
        raise ValueError("eps debe ser positivo y finito.")
    eps = format(Decimal(str(valor)).normalize(), "f")
    return "eps" + eps.replace(".", "" if eps.startswith("0.") else "p")


def nombre_run(modelo, entrada, variante=""):
    algoritmo = type(modelo).__name__.lower()
    p = modelo.get_params(deep=False)
    datos = entrada.parametros
    dim = f"{datos['n_pc']}pc" if datos["n_pc"] else f"{datos['n_variables_originales']}variables"
    if algoritmo == "kmeans":
        partes = [f"k{p['n_clusters']}"]
    elif algoritmo == "kmedoids":
        partes = [f"k{p['n_clusters']}", p["metric"]]
    elif algoritmo == "dbscan":
        partes = [p["metric"], codigo_eps(p["eps"]), f"min{p['min_samples']}"]
    else:
        raise ValueError("Algoritmo sin convención de nombres.")
    if variante:
        partes.append(variante)
    nombre = "_".join(["Clust", algoritmo, dim, *partes])
    if not re.fullmatch(r"Clust_[a-zA-Z0-9_-]+", nombre):
        raise ValueError("Usar identificadores de distancia y variante alfanuméricos.")
    return nombre


def metricas_run(modelo, entrada, segundos, metricas, evaluacion_final):
    """Solo agrega indicadores observados. -1 identifica ruido en DBSCAN."""
    etiquetas = np.asarray(modelo.labels_)
    if etiquetas.shape != (len(entrada.X),) or modelo.n_features_in_ != entrada.X.shape[1]:
        raise ValueError("El modelo ajustado no coincide con la matriz de Train.")
    if hasattr(modelo, "feature_names_in_") and list(modelo.feature_names_in_) != list(entrada.X):
        raise ValueError("El modelo usa otras columnas.")
    dbscan = type(modelo).__name__ == "DBSCAN"
    ruido = int((etiquetas == -1).sum())
    k = len(np.unique(etiquetas[etiquetas != -1]))
    if not math.isfinite(segundos) or segundos < 0:
        raise ValueError("Duración inválida.")
    salida = {"train_tiempo_entrenamiento_s": segundos, "train_n_clusters": k}
    if dbscan:
        salida.update(train_sin_agrupar=ruido, train_sin_agrupar_pct=100 * ruido / len(etiquetas))
    elif hasattr(modelo, "inertia_"):
        salida["train_inercia"] = float(modelo.inertia_)
    for etapa, valores in metricas.items():
        if etapa not in ("train", "validation", "validacion", "test") or (etapa == "test" and not evaluacion_final):
            raise ValueError("Test se reserva para la evaluación final.")
        for clave, valor in valores.items():
            if valor is None:
                continue
            nombre = f"{etapa}_{clave}"
            if (clave not in METRICAS or nombre in salida or
                    (dbscan and clave == "inercia") or
                    (not dbscan and clave.startswith("sin_agrupar")) or
                    (etapa == "train" and clave in {"silhouette", "dunn", "davies_bouldin",
                     "calinski_harabasz"} and not 2 <= k < len(etiquetas) - ruido)):
                raise ValueError(f"Métrica no aplicable o duplicada: {nombre}")
            if not math.isfinite(valor):
                raise ValueError(f"Métrica no finita: {nombre}")
            salida[nombre] = float(valor)
    return salida, pd.Series(etiquetas, name="cluster").value_counts().sort_index().rename("cantidad")


def exportar(carpeta, modelo, entrada, params, metricas, distribucion, tablas, graficos):
    versiones = {"python": platform.python_version()}
    for paquete in ("numpy", "pandas", "scipy", "scikit-learn", "scikit-learn-extra",
                    "joblib", "mlflow", "matplotlib", "plotly"):
        try:
            versiones[paquete] = version(paquete)
        except PackageNotFoundError:
            continue
    procedencia = dict(parametros=params, metricas=metricas, versiones=versiones,
                       commit=git(RAIZ, "rev-parse", "HEAD").decode().strip(),
                       rama=git(RAIZ, "branch", "--show-current").decode().strip(),
                       registro_sha256=sha(Path(__file__).read_bytes()))
    (carpeta / "procedencia.json").write_bytes(json_bytes(procedencia))
    joblib.dump(modelo, carpeta / "modelo.joblib", compress=3)
    joblib.dump(entrada.preprocesamiento, carpeta / "preprocesamiento.joblib", compress=3)
    distribucion.to_frame().to_csv(carpeta / "distribucion_train.csv")
    for grupo, objetos in (("tablas", tablas), ("graficos", graficos)):
        destino = carpeta / grupo
        destino.mkdir()
        for nombre, objeto in objetos.items():
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", nombre):
                raise ValueError("Usar nombres de artefactos sin rutas ni extensión.")
            if grupo == "tablas":
                objeto.to_csv(destino / f"{nombre}.csv")
            elif hasattr(objeto, "write_html"):
                objeto.write_html(str(destino / f"{nombre}.html"), include_plotlyjs=True)
            else:
                objeto.savefig(destino / f"{nombre}.png", dpi=150, bbox_inches="tight")


def registrar(cliente, modelo, entrada, *, descripcion, segundos, metricas=None,
              tablas=None, graficos=None, variante="", evaluacion_final=False):
    """Crea un run nuevo para un modelo ya ajustado y devuelve su ID verificado."""
    from mlflow.entities import Metric, Param

    if not descripcion.strip():
        raise ValueError("Describir la configuración experimental.")
    nombre = nombre_run(modelo, entrada, variante)
    parametros = dict(entrada.parametros, experimento=EXPERIMENTO, nombre=nombre,
                      algoritmo=type(modelo).__name__, descripcion=descripcion,
                      evaluacion_final=evaluacion_final)
    hiper = modelo.get_params(deep=False)
    parametros.update({f"modelo_{k}": v for k, v in hiper.items()})
    parametros["distancia"] = hiper.get("metric", "euclidean")
    valores, distribucion = metricas_run(modelo, entrada, segundos, metricas or {}, evaluacion_final)
    experimento = cliente.get_experiment_by_name(EXPERIMENTO)
    if experimento is None:
        eid = cliente.create_experiment(EXPERIMENTO)
        experimento = cliente.get_experiment(eid)
    if experimento.lifecycle_stage != "active":
        raise RuntimeError("Experimento no disponible.")
    with SesionTemporal() as sesion:
        carpeta = sesion.carpeta("fisico")
        exportar(carpeta, modelo, entrada, parametros, valores, distribucion,
                 tablas or {}, graficos or {})
        textos = {k: valor_parametro(k, v) for k, v in parametros.items()}
        tags = {"mlflow.runName": nombre, "fase": "3", "dataset_sha256": parametros["matriz_sha256"],
                "test_utilizado": str(any(k.startswith("test_") for k in valores)).lower()}
        rid = cliente.create_run(experimento.experiment_id, tags=tags).info.run_id
        try:
            ahora = int(time.time() * 1000)
            cliente.log_batch(rid, params=[Param(k, v) for k, v in textos.items()],
                              metrics=[Metric(k, float(v), ahora, 0) for k, v in valores.items()])
            registrado = cliente.get_run(rid).data
            if (any(registrado.params.get(k) != v for k, v in textos.items()) or
                    any(not math.isclose(registrado.metrics.get(k, math.nan), v)
                        for k, v in valores.items())):
                raise RuntimeError(f"Registro incompleto en {rid}")
            registrar_archivos(cliente, rid, carpeta, "fisico")
        except BaseException:
            cliente.set_terminated(rid, status="FAILED")
            raise
        cliente.set_terminated(rid, status="FINISHED")
        return rid
