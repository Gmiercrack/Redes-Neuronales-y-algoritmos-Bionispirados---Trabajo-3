"""Preguntas de negocio y ejemplos de usuarios del Módulo 3."""
import json

import numpy as np
import pandas as pd

from modulo_3_recomendacion.src import evaluate as ev, modelos


def usuarios_nuevos(ctx):
    """Pregunta 1: se simula que los usuarios de prueba no tienen historial (se ignoran sus
    interacciones de entrenamiento al recomendar) y se compara qué tan bien acierta cada estrategia."""
    ref = np.load(ctx.dir / "scores_referencia.npz")
    cont_red = np.load(ctx.dir / "scores_red_contenido.npz")["s"]
    estrategias = {"Popularidad global": ref["Popularidad"], "Reglas de preferencias": ref["Contenido"],
                   "Dos torres solo contenido": cont_red, "Aleatorio": ref["Aleatorio"]}
    filas = []
    base = ctx.cfg["semillas"]["base"]
    for n, s in estrategias.items():
        for K in ctx.cfg["evaluacion"]["ks"]:
            if n == "Aleatorio":  # media de 30 semillas, no una sola
                ms = [ev.metricas(modelos.puntaje_aleatorio(ctx.n_u, ctx.n_i, base + k), ctx.te_u, ctx.te_i, {}, K, ctx.n_i)[0]
                      for k in range(ctx.cfg["semillas"]["n_semillas"])]
                met = pd.DataFrame(ms).mean().to_dict()
            else:
                met = ev.metricas(s, ctx.te_u, ctx.te_i, {}, K, ctx.n_i)[0]
            filas.append({"estrategia": n, "K": K, **met})
    nombre = ctx.dest.Name.to_numpy()
    lugar = {n: float((nombre[ev.ranking(s, {}, ctx.te_u, 1)[:, 0]] == nombre[ctx.te_i]).mean()) for n, s in estrategias.items()}
    return pd.DataFrame(filas), lugar


def concentracion(ctx):
    """Pregunta 2: cuánto concentran los top-K y qué pasaría con la demanda por lugar."""
    reparto = pd.read_csv(ctx.dir / "reparto_lugares.csv", index_col=0)
    inter = pd.concat([ctx.hist[["UserID", "DestinationID"]], ctx.rev[["UserID", "DestinationID"]]])
    actual = (inter.merge(ctx.dest[["DestinationID", "Name"]], on="DestinationID").Name.value_counts(normalize=True) * 100)
    reparto["Histórico"] = actual.reindex(reparto.index).round(1)
    return reparto


def campana(ctx):
    """Pregunta 3: un lugar a promocionar, a qué grupo y cuántas conversiones.
    Para cada lugar, se toman los `tamano_grupo` usuarios con mayor puntaje promedio del modelo en los
    200 IDs del lugar. La probabilidad de interés del grupo se estima en prueba como la fracción de
    esos usuarios cuya última visita fue a ese lugar (sólo usuarios de prueba), y se compara con la
    tasa base. Conversiones = tamaño del grupo x P(interés | grupo) x tasa de conversión (SUPUESTO)."""
    s = np.load(ctx.dir / "scores_red.npz")["dos_torres"]
    nombre = ctx.dest.Name.to_numpy()
    neg = ctx.cfg["negocio"]
    filas = []
    te_lugar = pd.Series(nombre[ctx.te_i], index=ctx.te_u)
    for lugar in np.unique(nombre):
        puntaje = s[:, nombre == lugar].mean(1)
        orden_te = ctx.te_u[np.argsort(-puntaje[ctx.te_u])]
        n_g = min(neg["tamano_grupo_campana"], len(orden_te) // 2)
        grupo = orden_te[:n_g]
        p_grupo = float((te_lugar.loc[grupo] == lugar).mean())
        p_base = float((te_lugar == lugar).mean())
        top_users = np.argsort(-puntaje)[:neg["tamano_grupo_campana"]]
        u = ctx.users.iloc[top_users]
        perfil = u.Preferences.value_counts(normalize=True).round(2).to_dict()
        filas.append({"lugar": lugar, "tipo": ctx.dest.Type[nombre == lugar].iloc[0],
                      "p_interes_grupo": p_grupo, "p_interes_base": p_base, "lift": p_grupo / p_base if p_base else np.nan,
                      "conversiones_esperadas": neg["tamano_grupo_campana"] * p_grupo * neg["tasa_conversion_base"],
                      "conversiones_sin_modelo": neg["tamano_grupo_campana"] * p_base * neg["tasa_conversion_base"],
                      "perfil_grupo_preferencias": json.dumps(perfil, ensure_ascii=False)})
    return pd.DataFrame(filas).sort_values("lift", ascending=False)


def ejemplos(ctx, n=5):
    """5 usuarios con perfiles distintos: combinaciones de preferencias y cantidad de historial."""
    s = np.load(ctx.dir / "scores_red.npz")["dos_torres"]
    u = ctx.users.copy()
    u["n_ent"] = ctx.n_ent_usuario
    elegidos = []
    for pref in u.Preferences.unique():
        for cond in (u.n_ent >= 2, u.n_ent == 1):
            c = u[(u.Preferences == pref) & cond & u.index.isin(ctx.te_u)]
            if len(c):
                elegidos.append(int(c.index[0]))
    elegidos = elegidos[:n]
    nombre, tipo = ctx.dest.Name.to_numpy(), ctx.dest.Type.to_numpy()
    out = []
    for ui in elegidos:
        hist_i = sorted(ctx.excl_val.get(ui, set()))
        top = ev.ranking(s, ctx.excl_test, [ui], ctx.K)[0]
        te = ctx.te_i[list(ctx.te_u).index(ui)]
        out.append({"UserID": ui + 1, "nombre": ctx.users.Name[ui], "preferencias": ctx.users.Preferences[ui],
                    "historial_entrenamiento": [f"{nombre[i]} (ID {i + 1})" for i in hist_i],
                    "ultima_visita_prueba": f"{nombre[te]} (ID {te + 1})",
                    "top_recomendados": [f"{nombre[i]} (ID {i + 1})" for i in top],
                    "tipos_recomendados": pd.Series(tipo[top]).value_counts().to_dict(),
                    "acierto": bool(te in top)})
    return out


def main(ctx):
    nuevos, lugar_nuevos = usuarios_nuevos(ctx)
    nuevos.to_csv(ctx.dir / "negocio_p1_usuarios_nuevos.csv", index=False)
    conc = concentracion(ctx)
    conc.to_csv(ctx.dir / "negocio_p2_concentracion_lugares.csv")
    camp = campana(ctx)
    camp.to_csv(ctx.dir / "negocio_p3_campana.csv", index=False)
    ej = ejemplos(ctx)
    (ctx.dir / "ejemplos_usuarios.json").write_text(json.dumps(ej, indent=2, ensure_ascii=False, default=int))
    (ctx.dir / "negocio_p1_acierto_lugar.json").write_text(json.dumps(lugar_nuevos, indent=2))
    print("P1 usuarios nuevos (K=%d):\n" % ctx.K, nuevos[nuevos.K == ctx.K].round(4).to_string(index=False))
    print("Acierto de lugar top-1 sin historial:", json.dumps(lugar_nuevos))
    print("\nP2 reparto de recomendaciones por lugar (%):\n", conc.to_string())
    print("\nP3 campaña:\n", camp.drop(columns="perfil_grupo_preferencias").round(3).to_string(index=False))
    for e in ej:
        print(f"\nUsuario {e['UserID']} ({e['preferencias']}): historial {e['historial_entrenamiento']} | "
              f"prueba {e['ultima_visita_prueba']} | top tipos {e['tipos_recomendados']} | acierto {e['acierto']}")
