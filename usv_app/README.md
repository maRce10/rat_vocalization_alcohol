# Analizar VUS

Programa de escritorio para Windows que **detecta y clasifica vocalizaciones ultrasónicas (VUS) de 50 kHz de ratas** en grabaciones de audio. Fue desarrollado en el proyecto C3188 del Centro de Investigación en Neurociencias de la Universidad de Costa Rica.

![interfaz](captura_interfaz.png)

## Contenido

- [Instalación](#instalación)
- [Formato de las grabaciones](#formato-de-las-grabaciones)
- [Convertir todas a 250 kHz](#convertir-todas-las-grabaciones-a-250-khz-homogeneizar)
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

Busque **Analizar VUS** en el menú Inicio o use el acceso directo del escritorio. La primera vez puede tardar hasta un minuto en abrir mientras carga los modelos; las siguientes es más rápido. Para probarlo, analice una grabación corta con la opción **Solo detectar** (ver [Cómo usarlo](#cómo-usarlo)).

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
| **Frecuencia de muestreo** | **250 kHz** (ideal). Otras frecuencias de 150 kHz o más se pueden analizar con el ajuste automático (ver abajo) |
| **Canales** | Cualquier número. En grabaciones de varios canales se usa el canal escogido (1 por defecto) o el promedio de todos |
| **Profundidad** | Cualquiera (16 o 24 bits, enteros o punto flotante) |
| **Duración** | Cualquiera. Se puede analizar solo los primeros minutos |

### Ajuste automático del formato

En la sección **1. Grabaciones** hay tres controles:

- **"Ajustar automáticamente las grabaciones que no estén a 250 kHz"** (activado por defecto). Las grabaciones de 150 kHz o más se **remuestrean a 250 kHz** antes del análisis, con remuestreo polifásico. Si se desactiva, esas grabaciones no se analizan y aparecen en `errors.csv`. Las de menos de 150 kHz nunca se analizan.
- **"Canal a usar en grabaciones de varios canales"**: 1, 2, 3, 4 o el promedio de los canales. Las grabaciones de un solo canal se leen siempre tal cual.
- **"Revisar formato"** muestra, sin analizar nada, la frecuencia de muestreo, los canales y la duración de cada grabación, y qué se hará con ella: lista, se remuestreará, o tiene un problema. Si hay grabaciones que no están a 250 kHz y un canal, ofrece convertirlas todas (ver abajo).

Cada grabación que necesitó algún ajuste queda anotada en `ajustes_de_formato.csv` en la carpeta de resultados.

**Limitación importante:** remuestrear no recupera información que la grabación no tiene. Una grabación a una frecuencia *f* solo contiene sonidos de hasta *f*/2. Por eso:

- de **230 kHz en adelante** se conserva toda la banda que usan los modelos;
- **entre 150 y 230 kHz** falta la parte alta de la banda (por ejemplo, por encima de 96 kHz en grabaciones a 192 kHz), y se pueden perder o clasificar mal las llamadas más agudas. Hay que interpretar esos resultados con cautela y, de ser posible, grabar a 250 kHz.

Prueba con una grabación de C3188 de 3 minutos, analizada tal cual a 250 kHz y convertida a 192 kHz y estéreo:

| Análisis | 250 kHz original | 192 kHz remuestreada |
|---|---|---|
| Solo detectar (VUS) | 57 | 49 (−14 %) |
| Detectar y clasificar (VUS) | 59 | 61; 57 coinciden con las del original, y el 93 % de ellas tiene el mismo subtipo |

### Convertir todas las grabaciones a 250 kHz (homogeneizar)

Si sus grabaciones tienen distintas frecuencias de muestreo (por ejemplo, unas a 250 kHz y otras a 192 kHz), o varios canales, el programa puede dejarlas todas en el mismo formato: **250 kHz, un canal, FLAC de 16 bits**.

1. Agregue las grabaciones con **Agregar archivos...** o **Agregar carpeta...** (marque *incluir subcarpetas* si están repartidas en varias carpetas).
2. Si alguna tiene varios canales, escoja en **Canal a usar...** el canal del micrófono de la rata (o el promedio).
3. Presione **Revisar formato**. Si hay grabaciones que no están a 250 kHz y un canal, el programa pregunta si quiere convertirlas; responda **Sí**. (También puede presionar directamente **Convertir todas a 250 kHz...**.)
4. Escoja una carpeta **nueva y vacía** para las copias. Los archivos originales no se modifican.
5. Al terminar, el programa pregunta si quiere **reemplazar la lista por las copias convertidas**. Responda **Sí** y siga con el análisis normal (paso 2 de [Cómo usarlo](#cómo-usarlo)).

Detalles:

- Se convierten **todas** las grabaciones de la lista, también las que ya estaban a 250 kHz, para que la carpeta nueva quede completa y homogénea.
- Se respeta la estructura de subcarpetas, y si dos grabaciones tienen el mismo nombre, la segunda se guarda con `_2` al final.
- `conversion.csv`, en la carpeta nueva, dice para cada archivo: ruta original, frecuencia y canales originales, qué ajuste se hizo y dónde quedó la copia. Las grabaciones de menos de 150 kHz no se convierten y aparecen ahí con el error.
- Las copias sirven también para revisar en Raven las grabaciones tal como las ven los modelos.
- Convertir **no** recupera la banda que falta en grabaciones de menos de 230 kHz (ver la limitación arriba): las copias quedan a 250 kHz, pero sin sonido por encima de la mitad de la frecuencia original.
- Convertir antes o usar el ajuste automático da prácticamente los mismos resultados (las copias se guardan en 16 bits); convertir sirve para tener una sola carpeta homogénea, revisarla y reutilizarla.

En R: `usv_convert(files, out_dir, channel = 1)`.

## Cómo usarlo

1. **Grabaciones:** use "Agregar archivos..." o "Agregar carpeta..." (opcionalmente con subcarpetas) y revise las opciones de formato.
2. **Carpeta de resultados:** escoja dónde guardar los resultados.
3. **Opciones:**
   - *Detectar y clasificar en subtipos*, o *Solo detectar*. "Solo detectar" cuenta las VUS sin subtipos con el detector liviano y es mucho más rápido.
   - *Modelo de clasificación*: **Preciso** (4 modelos promediados; recomendado) o **Rápido** (1 modelo, unas 4 veces más rápido).
   - *Resultados*: solo las tablas de anotaciones, o también el resumen por grabación.
   - *Analizar solo los primeros ... minutos* (0 = toda la grabación).
4. Presione **Analizar**. "Cancelar" detiene el análisis al terminar la grabación en curso; las grabaciones ya analizadas quedan guardadas.

Tiempos aproximados en una computadora sin tarjeta gráfica, para una grabación de 15 min: Preciso unos 10 min, Rápido unos 2.5 min, Solo detectar alrededor de 1 min.

## Resultados

| Archivo | Contenido |
|---|---|
| `<grabación>.Table.1.selections.txt` | Tabla de selección de Raven: una fila por VUS, con inicio, fin y, si se clasificó, subtipo, secuencia de sub-unidades y confianza |
| `all_calls.csv` | Todas las VUS de todas las grabaciones |
| `subtype_counts.csv` | VUS de cada subtipo por grabación, total, minutos analizados y VUS por minuto (opción resumen) |
| `subtype_proportions.csv` | Proporción de cada subtipo por grabación (opción resumen) |
| `call_counts.csv` | VUS, minutos y VUS por minuto por grabación ("Solo detectar" con resumen) |
| `ajustes_de_formato.csv` | Grabaciones remuestreadas o de las que se usó un canal (si las hay) |
| `errors.csv` | Grabaciones que no se pudieron analizar y por qué (si las hay) |

Las cuentas son de **llamadas completas**: las sub-unidades a menos de 5 ms entre sí forman una sola llamada.

Subtipos: `flat`, `trill`, `complex` y los compuestos `complex-flat`, `complex-trills`, `step-flat`, `step-flat trills` y `step-trills trills`.

## Desempeño

Evaluado en 18 grabaciones de prueba independientes de C3188, que no se usaron para entrenar:

- Detecta el 94 % de las vocalizaciones, y el 91 % de las detecciones son vocalizaciones reales.
- Subtipo correcto en el 85 % de los casos (flat 81 %, trill 85 %, subtipos compuestos 29–77 %). Los subtipos compuestos poco frecuentes deben interpretarse con cautela.
- Las proporciones de subtipos por grabación coinciden en un 96 % (mediana) con la clasificación manual.

**Solo detectar** (detector liviano, una llamada se cuenta como acierto si se solapa al menos 50 % con la anotada):

| Grabaciones de prueba | Detecta | Detecciones reales | F1 |
|---|---|---|---|
| C3188 (con burucha, 18 grabaciones) | 91 % | 93 % | 0.92 |
| Proyecto anterior, con burucha (11 grabaciones) | 90 % | 85 % | 0.87 |
| Proyecto anterior, sin burucha (campo abierto, 4 grabaciones) | 85 % | 71 % | 0.77 |

## Modelos

Los modelos están en `usvtools/dist/modelos_usv/` y se incluyen dentro del instalador:

| Archivos | Modelo |
|---|---|
| `full{0-3}_det.pt`, `full{0-3}_sub.pt`, `full{0-3}_call.pt` | Ensamble de 4 juegos: detector de sub-unidades (CNN + GRU), CNN de sub-unidades y CNN de la llamada completa |
| `detector_liviano_1.pt`, `detector_liviano_2.pt`, `detector_liviano.json` | Detector liviano de llamadas completas (filtro 30–115 kHz) y sus umbrales, para "Solo detectar". Es un solo modelo para grabaciones **con y sin burucha**: se entrenó con el set curado (C3188 y grabaciones del proyecto anterior en jaula con burucha y en campo abierto sin burucha) |
| `usvtools/inst/python/rule_lookup.json` | Reglas de secuencia de sub-unidades → subtipo |

Los datos de entrenamiento curados (grabaciones de C3188 y del proyecto anterior, con y sin burucha) y todas las versiones de los modelos se documentan en el proyecto `rat_usv_training_data`.

## Uso desde R

El mismo motor está disponible en el paquete de R **usvtools** (carpeta `usvtools/`):

```r
usvtools::usv_detect("carpeta/con/grabaciones", "carpeta/resultados", summary = TRUE,
                     resample = TRUE, channel = 1)           # channel = "mean" para promediar canales
usvtools::usv_convert("carpeta/con/grabaciones", "carpeta/convertidas")   # copias a 250 kHz FLAC mono
usvtools::usv_app()                                          # interfaz en el navegador
```

## Cómo se genera el instalador

- **Automático (GitHub Actions):** el flujo `.github/workflows/build_windows.yml` corre en una máquina Windows de GitHub cada vez que cambian `usv_app/`, el motor (`usvtools/inst/python/`) o los modelos en la rama `master`. También se puede lanzar a mano desde la pestaña Actions ("Run workflow"). El flujo:
  1. instala Python 3.11 y PyTorch para CPU;
  2. copia los modelos a `usv_app/modelos`;
  3. empaqueta el programa con PyInstaller (`usv_gui.spec`);
  4. arma el instalador con Inno Setup (`setup.iss`);
  5. publica `AnalizarVUS_instalador.exe` como artefacto (30 días) y, en la rama `master`, en el Release `v<versión>` (la versión sale de `AppVersion` en `setup.iss`; si se recompila la misma versión, se reemplaza el `.exe` de ese Release). Para sacar una versión nueva, cambie `AppVersion` en `setup.iss` y `VERSION` en `usv_gui.py`.
- **Manual (en una computadora con Windows):** ejecute `build_windows.bat` en esta carpeta. Necesita Python 3.11 y, para el instalador, Inno Setup 6. Antes copie la carpeta `usvtools/dist/modelos_usv` como `usv_app/modelos`.

Archivos de esta carpeta: `usv_gui.py` (interfaz, tkinter), `usv_gui.spec` (PyInstaller), `setup.iss` (Inno Setup), `build_windows.bat` (compilación manual). El motor de análisis es `usvtools/inst/python/usvdetect.py`.
