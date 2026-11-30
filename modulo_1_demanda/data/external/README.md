# Datos externos del Módulo 1

| Archivo | Contenido | Fuente primaria | Cómo se generó |
|---|---|---|---|
| `festivos_colombia.csv` | Festivos 2020–2027 | Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos* (art. 1). Gestor Normativo, Función Pública: https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954 | `python -m modulo_1_demanda.src.calendario 2020 2027`. Fechas móviles desde el Domingo de Pascua (computus gregoriano). |
| `divipola.csv` | Códigos de municipios | DANE — DIVIPOLA | Pendiente |
| `temporadas_escolares.csv` | Calendario escolar | Secretarías de Educación | Pendiente |
