# Datos externos del Módulo 1

| Archivo | Contenido | Fuente primaria | Cómo se generó |
|---|---|---|---|
| `festivos_colombia.csv` | Festivos 2020–2027 | Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos* (art. 1). Gestor Normativo, Función Pública: https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954 | `python -m modulo_1_demanda.src.calendario 2020 2027`. Fechas móviles desde el Domingo de Pascua (computus gregoriano). |
| `divipola.csv` | Códigos de los 6 municipios de las rutas analizadas | Departamento Administrativo Nacional de Estadística (DANE). (2024). *División Político-Administrativa de Colombia — DIVIPOLA*. https://www.dane.gov.co/index.php/sistema-estadistico-nacional-sen/normas-y-estandares/nomenclaturas-y-clasificaciones/divipola | Extracto de los códigos DIVIPOLA (5 dígitos) de Medellín (05001), Rionegro (05615), Bogotá D.C. (11001), Villavicencio (50001), Armenia (63001) y Pereira (66001). |
| `temporadas_escolares.csv` | Calendario escolar | Secretarías de Educación | Pendiente |
