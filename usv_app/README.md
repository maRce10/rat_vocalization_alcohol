# Analizar VUS

Programa de escritorio para Windows que **detecta y clasifica vocalizaciones ultrasónicas (VUS) de 50 kHz de ratas** en grabaciones de audio, y también **cuenta las VUS de 22 kHz**. Fue desarrollado en el proyecto C3188 del Centro de Investigación en Neurociencias de la Universidad de Costa Rica.

![interfaz](captura_interfaz.png)

## Contenido

- [Instalación](#instalación)
- [Formato de las grabaciones](#formato-de-las-grabaciones)
- [Cómo usarlo](#cómo-usarlo)
- [Resultados](#resultados)
- [Desempeño](#desempeño)
- [Modelos](#modelos)
- [Uso desde R](#uso-desde-r)
- [Cómo se genera el instalador](#cómo-se-genera-el-instalador)

## Instalación

Requisitos: Windows 10 u 11 de 64 bits, unos 2 GB de espacio libre y 8 GB de RAM o más (las grabaciones largas se cargan completas en memoria). No hace falta tener Python ni R, y el programa funciona sin internet una vez instalado.

### 1. Descargar el instalador

**Descarga directa:** [AnalizarVUS_instalador.exe](https://github.com/maRce10/rat_vocalization_alcohol/releases/latest/download/AnalizarVUS_instalador.exe) (unos 320 MB). No hace falta cuenta de GitHub.

Ese enlace siempre baja la versión más reciente. También puede abrir la página de [versiones (Releases)](https://github.com/maRce10/rat_vocalization_alcohol/releases/latest) y hacer clic en `AnalizarVUS_instalador.exe` en la sección **Assets**.

El navegador puede advertir que el archivo "no se descarga con frecuencia" o "podría ser peligroso", porque no está firmado digitalmente. En Edge: pase el ratón sobre la descarga → **⋯** → **Conservar** → **Mostrar más** → **Conservar de todas formas**. En Chrome: **Descargar de todas formas** (o **Conservar**).

### 2. Instalar

1. Haga doble clic en `AnalizarVUS_instalador.exe`.
2. Windows puede mostrar el aviso azul **"Windows protegió su PC"**, porque el instalador no está firmado digitalmente. Haga clic en **Más información** y luego en **Ejecutar de todas formas**.
3. Si pregunta para quién instalar, escoja **Instalar solo para mí**: así no necesita permisos de administrador. (Con "para todos los usuarios" se instala en `C:\Archivos de programa` y pide la contraseña de administrador.)
4. Acepte la carpeta propuesta, marque **Crear un acceso directo en el escritorio** si lo quiere y presione **Instalar**. Tarda uno o dos minutos.
5. Al final deje marcado **Abrir Analizar VUS** y presione **Finalizar**.

### 3. Abrir el programa

Busque **Analizar VUS** en el menú Inicio o use el acceso directo del escritorio. La primera vez puede tardar hasta un minuto en abrir mientras carga los modelos; las siguientes es más rápido. Para probarlo, analice una grabación corta con la opción **Contar VUS de 50 kHz** (ver [Cómo usarlo](#cómo-usarlo)).

El programa usa la tarjeta gráfica solo si la versión de PyTorch incluida la reconoce; si no, usa el procesador, lo que es más lento pero da los mismos resultados.

### Actualizar o desinstalar

- **Actualizar:** descargue el instalador nuevo desde el mismo enlace y ejecútelo encima; reemplaza la versión anterior y no hace falta desinstalar antes.
- **Desinstalar:** Configuración → Aplicaciones → **Analizar VUS** → Desinstalar. Los resultados que guardó en otras carpetas no se borran.

### Si algo falla

- **El antivirus borra o bloquea el `.exe`:** es un falso positivo frecuente con programas empaquetados con PyInstaller. Restaure el archivo desde la cuarentena del antivirus o pida al encargado de informática que lo permita.
- **El enlace de descarga da error 404:** todavía no se ha publicado ninguna versión, o se está compilando una nueva (tarda unos 15 minutos). Como alternativa, en [Actions → build-windows-installer](https://github.com/maRce10/rat_vocalization_alcohol/actions/workflows/build_windows.yml) (con sesión iniciada en GitHub) abra la ejecución más reciente con ✓ verde y descargue el artefacto **AnalizarVUS_instalador** (un `.zip` con el `.exe`, disponible 30 días).
- **El programa se cierra o se queda sin memoria con grabaciones largas:** cierre otros programas o use una computadora con más RAM.
- **Alternativa sin instalador:** el paquete de R `usvtools` hace lo mismo desde R (ver [Uso desde R](#uso-desde-r)).

## Formato de las grabaciones

Los modelos se entrenaron con espectrogramas de grabaciones a **250 kHz**: ventanas de 1.024 ms, de 15 a 120 kHz. Las vocalizaciones de 50 kHz ocupan entre 30 y 115 kHz.

| | Requisito |
|---|---|
| **Formato del archivo** | WAV, FLAC o AIFF (`.wav`, `.flac`, `.aif`, `.aiff`; también `.w64`, `.rf64`), en mayúsculas o minúsculas |
| **Frecuencia de muestreo** | **250 kHz**. Las grabaciones a otras frecuencias (150 kHz o más) hay que **homogeneizarlas** primero con el botón del programa (ver abajo); el programa no analiza nada que no esté a 250 kHz |
| **Canales** | Cualquier número. En grabaciones de varios canales se analiza el **primer canal**; no hace falta convertirlas |
| **Profundidad** | Cualquiera (16 o 24 bits, enteros o punto flotante) |
| **Duración** | Cualquiera. Se puede analizar solo los primeros minutos |

### Revisión del formato y homogeneización

El programa **solo analiza grabaciones a 250 kHz**, la frecuencia de todas las grabaciones con que se entrenaron los modelos. Para que nadie analice por error grabaciones en otro formato:

1. **Al agregar grabaciones** (archivos o carpeta), el programa revisa en ese momento la frecuencia de muestreo de cada una. En la lista, cada grabación queda marcada:
   - **✓** lista (a 250 kHz), o ya homogeneizada antes (se analiza su copia a 250 kHz);
   - **⚠** no está a 250 kHz: hay que homogeneizarla;
   - **✗** no se puede analizar (menos de 150 kHz o archivo dañado). El programa ofrece quitarlas de la lista.

   Debajo de la lista, un mensaje en verde o rojo resume el estado.
2. Si hay grabaciones con **⚠**, el programa avisa que hay que **homogeneizarlas** y pregunta si hacerlo ahora. También se puede hacer después con el botón **Homogeneizar (convertir a 250 kHz)**.
3. **Homogeneizar** guarda una copia a 250 kHz (primer canal, FLAC de 16 bits) de cada grabación con ⚠, en una subcarpeta **`convertidas_250kHz`** dentro de la carpeta de esa grabación. Los originales no se modifican, y las grabaciones que ya están a 250 kHz no se copian. Cada subcarpeta tiene un `conversion.csv` con la ruta original, la frecuencia y los canales originales y el ajuste hecho.
4. El botón **Analizar** no corre los modelos mientras haya grabaciones con ⚠ o ✗. Al analizar, el programa usa automáticamente las copias a 250 kHz en lugar de los originales.

**Cómo distingue el programa originales y copias:** la lista siempre muestra las grabaciones originales. Para cada original que no está a 250 kHz, el programa busca su copia en `convertidas_250kHz/<nombre>.flac`, en la misma carpeta del original, y comprueba en el `conversion.csv` de esa subcarpeta que fue hecha a partir de ese archivo y después de su última modificación. Si la copia es válida, el original queda con ✓ y al analizar se usa la copia; los originales a 250 kHz se analizan tal cual. Si en la lista quedan a la vez un original y su copia, se analiza una sola vez.

Si después vuelve a agregar la misma carpeta, el programa encuentra las copias ya hechas y no las vuelve a convertir. Solo lo hace si el original cambió. Al agregar una carpeta con subcarpetas, las carpetas `convertidas_250kHz` se omiten, para no contar dos veces la misma grabación.

**Grabaciones de varios canales:** se analiza siempre el **primer canal**, tanto en grabaciones a 250 kHz (que no se convierten) como en las copias homogeneizadas. Si el micrófono de la rata está en otro canal, separe ese canal antes (por ejemplo en Audacity o Raven).

**Limitación importante:** remuestrear no recupera información que la grabación no tiene. Una grabación a una frecuencia *f* solo contiene sonidos de hasta *f*/2. Por eso:

- de **230 kHz en adelante** se conserva toda la banda que usan los modelos;
- **entre 150 y 230 kHz** falta la parte alta de la banda (por ejemplo, por encima de 96 kHz en grabaciones a 192 kHz), y se pueden perder o clasificar mal las llamadas más agudas. Hay que interpretar esos resultados con cautela y, de ser posible, grabar a 250 kHz.

Prueba con una grabación de C3188 de 3 minutos, analizada tal cual a 250 kHz y después convertida a 192 kHz y estéreo y homogeneizada de nuevo a 250 kHz:

| Análisis | 250 kHz original | 192 kHz remuestreada |
|---|---|---|
| Contar VUS de 50 kHz (detector de la versión 0.2.0) | 57 | 49 (−14 %) |
| Clasificar VUS de 50 kHz (VUS) | 59 | 61; 57 coinciden con las del original, y el 93 % de ellas tiene el mismo subtipo |

## Cómo usarlo

1. **Grabaciones:** use "Agregar archivos..." o "Agregar carpeta..." (opcionalmente con subcarpetas). Si el programa avisa que hay grabaciones que no están a 250 kHz, responda **Sí** para homogeneizarlas (ver [Revisión del formato y homogeneización](#revisión-del-formato-y-homogeneización)). Siga cuando el mensaje debajo de la lista esté en verde.
2. **Carpeta de resultados:** escoja dónde guardar los resultados.
3. **Opciones:**
   - *Análisis*:
     - **Contar VUS de 50 kHz (rápido)**: cuenta las VUS de 50 kHz sin subtipos con el detector liviano.
     - **Contar VUS de 22 kHz (rápido)**: cuenta las VUS de 22 kHz (llamadas largas entre 20 y 30 kHz) con su propio detector liviano.
     - **Contar VUS de 50 y de 22 kHz (rápido)**: corre los dos contadores.
     - **Clasificar VUS de 50 kHz en subtipos**: detecta las VUS de 50 kHz y las clasifica (más lento).
     - **Clasificar VUS de 50 kHz en subtipos y contar VUS de 22 kHz**: corre la clasificación de 50 kHz y el contador de 22 kHz.
   - *Las grabaciones tienen burucha*: márquela si las grabaciones son con burucha. Si además el análisis incluye las VUS de 22 kHz, el programa muestra una **precaución**: el desempeño del contador de 22 kHz con burucha es pobre (solo se validó sin burucha; ver [Desempeño](#desempeño)). Al presionar Analizar pregunta si seguir de todos modos, y deja la precaución en `ADVERTENCIA_22kHz.txt`. Los modelos de 50 kHz funcionan con y sin burucha; sin burucha, el contador de 50 kHz aplica además un filtro de falsos positivos (ver [Desempeño](#desempeño)).
   - *Modelo de clasificación*: **Preciso** (4 modelos promediados; recomendado) o **Rápido** (1 modelo, unas 4 veces más rápido).
   - *Resultados*: solo las tablas de anotaciones, o también el resumen por grabación.
   - *Analizar solo los primeros ... minutos* (0 = toda la grabación).
4. Presione **Analizar**. La barra de progreso avanza también dentro de cada grabación y muestra el porcentaje y el tiempo que falta (estimado). "Cancelar" detiene el análisis al terminar la grabación en curso; las grabaciones ya analizadas quedan guardadas.

Tiempos aproximados en una computadora sin tarjeta gráfica, para una grabación de 15 min: clasificar con Preciso unos 10 min, con Rápido unos 2.5 min; cada contador (50 o 22 kHz) alrededor de 1 min.

### Contar VUS (paso a paso)

1. Abra **Analizar VUS** y agregue las grabaciones con **Agregar carpeta...** (marque *incluir subcarpetas* si están en varias carpetas).
2. Si el programa avisa que hay grabaciones que no están a 250 kHz, presione **Sí** para homogeneizarlas. Espere a que termine; el mensaje debajo de la lista debe quedar en verde. Si alguna queda con ✗, quítela de la lista con **Quitar seleccionadas**.
3. En **2. Carpeta donde guardar los resultados**, presione **Escoger...**.
4. En **3. Opciones** escoja **Contar VUS de 50 kHz**, **Contar VUS de 22 kHz** o **Contar VUS de 50 y de 22 kHz**, marque **Las grabaciones tienen burucha** si corresponde, y escoja **Anotaciones y resumen por grabación**. Deje *Analizar solo los primeros … minutos* en 0, o ponga el mismo número de minutos para todas las sesiones si quiere compararlas con la misma duración.
5. Presione **Analizar** y, al terminar, **Abrir la carpeta de resultados**.
6. Los conteos están en `call_counts.csv` (`call_counts_22kHz.csv` para las de 22 kHz; con las dos, también en `resumen_50_y_22kHz.csv`): número de VUS, minutos analizados y **VUS por minuto** de cada grabación. Para revisar las detecciones, abra cada grabación en Raven con su tabla `<grabación>.Table.1.selections.txt` (`<grabación>.22kHz.Table.1.selections.txt`).

Con grabaciones que originalmente estaban por debajo de 230 kHz (por ejemplo, 192 kHz), "Contar VUS de 50 kHz" puede encontrar menos VUS (−14 % en la prueba de arriba). Si necesita conteos comparables, use **Clasificar VUS de 50 kHz** con el modelo **Preciso** y tome el total de `subtype_counts.csv`, que también trae VUS por minuto. No compare directamente conteos de grabaciones hechas a distintas frecuencias de muestreo.

## Resultados

| Archivo | Contenido |
|---|---|
| `<grabación>.Table.1.selections.txt` | Tabla de selección de Raven (solo encabezados si no hubo detecciones): una fila por VUS, con inicio, fin y, si se clasificó, subtipo, secuencia de sub-unidades y confianza |
| `all_calls.csv` | Todas las VUS de todas las grabaciones |
| `subtype_counts.csv` | VUS de cada subtipo por grabación, total, minutos analizados y VUS por minuto (opción resumen) |
| `subtype_proportions.csv` | Proporción de cada subtipo por grabación (opción resumen) |
| `call_counts.csv` | VUS, minutos y VUS por minuto por grabación (contar VUS de 50 kHz, con resumen) |
| `<grabación>.22kHz.Table.1.selections.txt`, `all_calls_22kHz.csv`, `call_counts_22kHz.csv` | Lo mismo para las VUS de 22 kHz (cajas de 15 a 35 kHz en Raven) |
| `resumen_50_y_22kHz.csv` | Cuando se analizan las dos: VUS de 50 kHz y de 22 kHz, minutos y VUS por minuto de cada una, por grabación (con resumen) |
| `ADVERTENCIA_22kHz.txt` | Solo si se contaron VUS de 22 kHz en grabaciones marcadas con burucha: recuerda que el desempeño con burucha es pobre |
| `ajustes_de_formato.csv` | Grabaciones analizadas a partir de su copia a 250 kHz (con la ruta de la copia) y grabaciones de varios canales (se analizó el canal 1), si las hay |
| `errors.csv` | Grabaciones que no se pudieron analizar y por qué (si las hay) |

**Todos los resultados se refieren a la grabación original**, también cuando se analizó su copia homogeneizada a 250 kHz: los nombres de las tablas, la columna `archivo` y la columna `ruta` son los del original, y los tiempos son los mismos (remuestrear no cambia los tiempos), así que las tablas de Raven se pueden abrir sobre el original o sobre la copia. `ajustes_de_formato.csv` indica qué grabaciones se analizaron a partir de su copia y dónde está. Si dos grabaciones de carpetas distintas tienen el mismo nombre, la segunda lleva `_2` en sus resultados (la columna `ruta` dice cuál es cuál).

Las cuentas son de **llamadas completas**: las sub-unidades a menos de 5 ms entre sí forman una sola llamada.

Subtipos: `flat`, `trill`, `complex` y los compuestos `complex-flat`, `complex-trills`, `step-flat`, `step-flat trills` y `step-trills trills`.

## Desempeño

Evaluado en 18 grabaciones de prueba independientes de C3188, que no se usaron para entrenar:

- Detecta el 94 % de las vocalizaciones, y el 91 % de las detecciones son vocalizaciones reales.
- Subtipo correcto en el 85 % de los casos (flat 81 %, trill 85 %, subtipos compuestos 29–77 %). Los subtipos compuestos poco frecuentes deben interpretarse con cautela.
- Las proporciones de subtipos por grabación coinciden en un 96 % (mediana) con la clasificación manual.

**Contar VUS de 50 kHz** (detector liviano; una llamada se cuenta como acierto si se solapa al menos 50 % con la anotada; las de 22 kHz no cuentan):

| Grabaciones de prueba | Detecta | Detecciones reales | F1 |
|---|---|---|---|
| C3188 (con burucha, 18 grabaciones) | 93 % | 91 % | 0.92 |
| Proyecto anterior, con burucha (11 grabaciones) | 93 % | 88 % | 0.90 |
| Proyecto anterior, sin burucha (campo abierto, 4 grabaciones) | 89 % | 76 % | 0.82 |

**Filtro de falsos positivos** (análogo al Random Forest de ohun). Cuando la casilla *Las grabaciones tienen burucha* **no** está marcada, cada detección de 50 kHz pasa por un segundo filtro: una regresión logística que, con 24 medidas de la detección (probabilidades del detector, duración, frecuencia pico y su variación, ancho de banda, entropía, relación señal/ruido contra el ruido alrededor, detecciones vecinas), decide si es una llamada o una detección falsa. Se entrenó con detecciones "fuera de muestra" de las grabaciones de entrenamiento (el detector se reentrenó en 4 particiones para que cada grabación se analizara con un modelo que no la vio). En las grabaciones sin burucha sube la precisión de 69 % a 76 % y el F1 de 0.78 a 0.82 (la concordancia del conteo por grabación, de 0.92 a 0.98). En grabaciones con burucha no mejoraba (F1 0.92 y 0.90 con y sin filtro), así que allí se usa el filtro anterior (probabilidad media del detector ≥ 0.55). Si se aplicara por error a grabaciones con burucha, el resultado es casi el mismo. Las detecciones de más que quedan sin burucha están casi todas en dos grabaciones, posiblemente con llamadas que no se anotaron.

**Contar VUS de 22 kHz** (detector liviano entrenado solo con las llamadas de 22 kHz del proyecto anterior; C3188 no tiene llamadas de 22 kHz anotadas):

| Grabaciones de prueba | Detecta | Detecciones reales | F1 |
|---|---|---|---|
| Proyecto anterior, sin burucha (4 grabaciones, 46 llamadas) | 91 % | 79 % | 0.85 |
| Proyecto anterior, con burucha (11 grabaciones, 14 llamadas) | 21 % | 38 % | 0.27 |

**No está validado en grabaciones con burucha**: allí hay muy pocas llamadas de 22 kHz anotadas para entrenar y evaluar (51 y 14), y son cortas y distintas de las de campo abierto. Si lo usa en grabaciones con burucha, revise las detecciones en Raven.

## Modelos

Los modelos están en `usvtools/dist/modelos_usv/` y se incluyen dentro del instalador:

| Archivos | Modelo |
|---|---|
| `full{0-3}_det.pt`, `full{0-3}_sub.pt`, `full{0-3}_call.pt` | Ensamble de 4 juegos: detector de sub-unidades (CNN + GRU), CNN de sub-unidades y CNN de la llamada completa |
| `detector_liviano_1.pt`, `detector_liviano_2.pt`, `detector_liviano.json` | Detector liviano de llamadas completas de 50 kHz (todo el espectrograma, 15–120 kHz) y sus umbrales, para contar VUS de 50 kHz. Es un solo modelo para grabaciones **con y sin burucha**: se entrenó con el set curado (C3188 y grabaciones del proyecto anterior en jaula con burucha y en campo abierto sin burucha), sin las llamadas de 22 kHz |
| `contador_22khz_1.pt`, `contador_22khz_2.pt`, `contador_22khz.json` | Detector liviano de llamadas de 22 kHz (filtro 15–35 kHz) y sus umbrales, para contar VUS de 22 kHz; entrenado con las llamadas de 22 kHz del proyecto anterior |
| `usvtools/inst/python/rule_lookup.json` | Reglas de secuencia de sub-unidades → subtipo |

Los datos de entrenamiento curados (grabaciones de C3188 y del proyecto anterior, con y sin burucha) y todas las versiones de los modelos se documentan en el proyecto `rat_usv_training_data`.

## Uso desde R

El mismo motor está disponible en el paquete de R **usvtools** (carpeta `usvtools/`). Funciona igual que el programa: `usv_detect()` no analiza nada si alguna grabación no está a 250 kHz y pide homogeneizarlas antes; las copias hechas con `usv_homogenize()` se usan automáticamente.

```r
usvtools::usv_check_format("carpeta/con/grabaciones")   # frecuencia de cada grabación y si hay que homogeneizarla
usvtools::usv_homogenize("carpeta/con/grabaciones")     # copias a 250 kHz en subcarpetas convertidas_250kHz
usvtools::usv_detect("carpeta/con/grabaciones", "carpeta/resultados")   # clasificar VUS de 50 kHz
usvtools::usv_detect("carpeta/con/grabaciones", "carpeta/resultados", analysis = "count50_22", bedding = FALSE)
# analysis: "count50", "count22", "count50_22", "classify50" o "classify50_count22"; bedding = TRUE avisa del desempeño pobre de 22 kHz
usvtools::usv_app()                                     # interfaz en el navegador (mismo flujo que el programa)
```

## Cómo se genera el instalador

- **Automático (GitHub Actions):** el flujo `.github/workflows/build_windows.yml` corre en una máquina Windows de GitHub cada vez que cambian `usv_app/`, el motor (`usvtools/inst/python/`) o los modelos en la rama `master`. También se puede lanzar a mano desde la pestaña Actions ("Run workflow"). El flujo:
  1. instala Python 3.11 y PyTorch para CPU (el programa no usa torchvision: la ResNet-18 está escrita en el motor);
  2. copia los modelos a `usv_app/modelos`;
  3. empaqueta el programa con PyInstaller (`usv_gui.spec`) y lo prueba: `AnalizarVUS.exe --selftest informe.txt` carga todos los modelos y analiza una grabación sintética con los dos análisis; si falla, no se publica el instalador;
  4. arma el instalador con Inno Setup (`setup.iss`);
  5. publica `AnalizarVUS_instalador.exe` como artefacto (30 días) y, en la rama `master`, en el Release `v<versión>` (la versión sale de `AppVersion` en `setup.iss`; si se recompila la misma versión, se reemplaza el `.exe` de ese Release). Para sacar una versión nueva, cambie `AppVersion` en `setup.iss` y `VERSION` en `usv_gui.py`.
- **Manual (en una computadora con Windows):** ejecute `build_windows.bat` en esta carpeta. Necesita Python 3.11 y, para el instalador, Inno Setup 6. Antes copie la carpeta `usvtools/dist/modelos_usv` como `usv_app/modelos`.

Archivos de esta carpeta: `usv_gui.py` (interfaz, tkinter), `usv_gui.spec` (PyInstaller), `setup.iss` (Inno Setup), `build_windows.bat` (compilación manual). El motor de análisis es `usvtools/inst/python/usvdetect.py`.
