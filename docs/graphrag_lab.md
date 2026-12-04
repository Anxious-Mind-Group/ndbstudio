# Laboratorio GraphRAG (web y TUI)

El laboratorio es una pestaña del workbench web, y una pantalla de la TUI
(`:lab`), para probar generación
aumentada con recuperación sobre la base abierta. Eliges un modelo, haces una
pregunta, comparas estrategias de recuperación lado a lado y ves qué nodos le
llegaron al modelo.

Va detrás de la feature `lab` de cargo, apagada por defecto:

```sh
cargo run --features lab -- --web ruta/al/grafo.db
cargo run --features lab -- ruta/al/grafo.db     # TUI; luego :lab
```

Sin la feature, el binario no lleva cliente HTTP, ni MCP, ni rutas del
laboratorio, y la pestaña no aparece.

## Modelos

Los proveedores se leen del entorno al arrancar el servidor. Las llaves no
pasan por el navegador y NDBStudio no las escribe en disco.

| Proveedor | Se activa cuando | URL base |
|---|---|---|
| Ollama | siempre | `OLLAMA_HOST` o `http://127.0.0.1:11434` |
| Anthropic | existe `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` o la API pública |
| OpenAI | existe `OPENAI_API_KEY` | `OPENAI_BASE_URL` o la API pública |
| Propio (compatible con OpenAI) | existe `NDBSTUDIO_LLM_BASE_URL` | esa URL; la llave va en `NDBSTUDIO_LLM_API_KEY` |

Cuenta como remoto todo lo que no corre en esta máquina:
- las APIs hospedadas;
- cualquier URL base que no sea loopback;
- los modelos cloud de Ollama (etiquetas que terminan en `cloud`).

La primera vez que una corrida, un embebido o la escritura de reportes van a
mandar datos a un modelo remoto, el laboratorio pide confirmación, que dura lo
que dure la sesión del navegador. Los modelos locales nunca la piden.

## Preparar una base

La tarjeta "Prepare data" escribe en la base. Cada acción queda en el timeline.

- **Embed nodes**: embebe el texto de cada nodo de una etiqueta con el modelo
  de embeddings. Usa las propiedades elegidas o, si no eliges ninguna, todas
  las de texto. Los vectores se guardan bajo una etiqueta de modelo (por
  defecto, el nombre del modelo). Se saltan los nodos que ya tienen vector con
  esa etiqueta.
- **Full-text index**: ejecuta `create index on Label(prop) type fulltext`. El
  motor nombra los índices `<Label>_<property>`, así que una propiedad que ya
  tiene índice hash o btree no puede tener además uno de texto completo.
- **Communities**: corre Leiden jerárquico sobre el grafo, sin contar los nodos
  del laboratorio, y guarda nodos `Community` en la partición `ndbstudio_lab`.
  - **Write reports** pide al modelo de chat un título, un resumen y una
    calificación por comunidad, y los guarda como nodos `Report`.
  - Si reconstruyes con la misma partición, los reportes vigentes se conservan
    y las comunidades que cambiaron quedan marcadas como desactualizadas.

## Modos de recuperación

| Modo | Semillas | Expansión | Requiere |
|---|---|---|---|
| Vector | búsqueda vectorial | — | embeddings |
| Text | búsqueda de texto completo | — | índice full-text |
| Hybrid | ambas, fusionadas con RRF | — | cualquiera de los dos |
| Hybrid + BFS | híbrida | vecindario en anchura | cualquiera de los dos |
| Hybrid + PPR | híbrida | vecindario ordenado por Personalized PageRank | cualquiera de los dos |
| Global | — | map-reduce sobre los reportes de comunidad | reportes |
| Agentic | — | el modelo llama herramientas del grafo (y de MCP) | modelo con tool calling |

Cada corrida registra:
- sus pasos y tiempos;
- las semillas con sus rangos;
- el contexto que se mandó al modelo;
- la respuesta;
- los tokens usados y cuántas llamadas al modelo hizo.

Las respuestas citan nodos como `[n3]`. Las citas y las semillas se pueden
pulsar, y **Show in graph** resalta en la pestaña Graph el contexto de la
corrida.

Las corridas se guardan por base en `~/.ndstudio/lab_runs/` (las 200 más
recientes). En el timeline aparecen como entradas `lab: …`, que no se pueden
re-ejecutar como NQL.

Mientras una corrida trabaja, su tarjeta (y la pestaña Answer de la TUI)
muestra cada paso al terminar y la respuesta mientras el modelo la escribe.
Los modos locales transmiten la respuesta token a token; global y las rondas
con herramientas del agente la muestran cuando está completa. Cancel detiene
la corrida y no se guarda nada. Los clientes pueden usar
`POST /api/lab/run/stream` (server-sent events `step`, `text` y al final
`done` con la corrida guardada) o `POST /api/lab/run` (una sola respuesta
JSON).

Los modelos de razonamiento (qwen3, deepseek-r1…) gastan tokens pensando antes
de responder. Si una corrida dice que el modelo se detuvo en el límite de
tokens, sube "max tokens". Por eso el modelo de chat por defecto evita los
modelos con nombre de razonador.

La temperatura solo se manda a los proveedores compatibles con OpenAI (Ollama,
OpenAI y el personalizado). Los modelos actuales de Claude no la aceptan, así
que a Anthropic no se le manda.

### Vectores guardados

El motor no lista las etiquetas de embeddings, así que el laboratorio prueba
una muestra de hasta 24 nodos con cada modelo de embeddings local (y con la
etiqueta escrita en "Vector tag in the database"). Con eso:
- si no elegiste un modelo de embeddings, se usa el que tiene vectores en la
  base;
- si eliges uno sin vectores, el laboratorio avisa que la búsqueda vectorial no
  encontrará nada;
- bajo los modos se dice cuáles van a fallar con los datos actuales (sin
  vectores, sin índice full-text o sin reportes).

Al comparar varios modos se hace una petición por modo: cada tarjeta se llena
en cuanto termina la suya. **Cancel** corta la corrida en curso: el servidor la
descarta y no queda en el historial. Las que ya terminaron se conservan.

Cada tarjeta dibuja el contexto de la corrida como un grafo pequeño: las
semillas van rellenas y los nodos citados con un anillo. Al pulsar un nodo se
muestra su nombre, con un enlace para abrirlo en la pestaña Graph; ahí, "← Back
to Lab" regresa a la tarjeta. Los pasos se ven como una cascada con el tiempo
de cada uno.

Con dos o más corridas, una tabla resume tiempo, llamadas, tokens, semillas,
semillas compartidas, nodos de contexto y nodos citados. Las tarjetas alinean
sus secciones y cada semilla se marca "in all" (la eligieron todos los modos)
o "only here" (solo ese modo).

Mientras la pestaña Lab está activa, el editor NQL y el panel de esquema se
ocultan para dar todo el ancho a la comparación; "Show editor & schema" los
devuelve.

Los tipos que escribe el laboratorio (`Community`, `Report`, `IN_COMMUNITY`,
`PARENT_OF`, `SUMMARIZES`) van aparte: en el esquema se agrupan bajo "GraphRAG
artifacts", no aparecen en las consultas sugeridas y el grafo los oculta salvo
que marques "Show lab nodes" o formen parte del contexto de una corrida.

## Conjuntos de evaluación

Un conjunto de evaluación es una lista de preguntas, cada una con los nodos que
una buena recuperación debería alcanzar (anclas) y, si se quiere, palabras que
una buena respuesta contiene. En el editor, una línea por pregunta:

```
Which families married into the Medici? | anchors: Albizzi, Ridolfi | expect: Albizzi
```

Las anclas son nombres de nodo (como se ven en el grafo) o ids; un nombre que
comparten varios nodos cuenta como alcanzado si se alcanza cualquiera de ellos.
El conjunto no se guarda mientras un nombre no corresponda a ningún nodo.
"Add to eval set" en la tarjeta de una corrida agrega su pregunta con los nodos
que citó la respuesta (o las tres primeras semillas) como anclas.

Una evaluación califica cada pregunta en los modos marcados:

| Medida | Significado |
|---|---|
| context | proporción de anclas en el contexto enviado al modelo (el número principal de la celda) |
| seeds | proporción de anclas entre las semillas |
| cited | proporción de anclas que citó la respuesta |
| words | proporción de palabras esperadas en la respuesta |

"Retrieval only" (activado por defecto) detiene cada corrida al armar el
contexto: no llama al modelo, así que es rápido y gratis, y deja fuera global y
agéntico porque necesitan el modelo para recuperar. Las corridas de una
evaluación no entran al historial; cada evaluación terminada guarda un reporte
(los 10 más recientes por conjunto) y una entrada en el timeline. Los reportes
apuntan a las preguntas por posición: editar, reordenar o quitar una pregunta
los descarta; agregar preguntas al final los conserva. "Details" bajo la matriz
lista, por pregunta y modo, las anclas y palabras que faltaron. Los conjuntos
se guardan por base en `~/.ndstudio/lab_evals/`.

## MCP

### La base como servidor MCP

El servidor web expone la base abierta en `/mcp` (streamable HTTP) con
herramientas de solo lectura: `schema_info`, `nql_query`, `search`,
`neighborhood`, `get_node` y `community_reports`.

El laboratorio muestra la URL y el token bearer. El token es
`NDBSTUDIO_MCP_TOKEN` (16 caracteres o más) o uno aleatorio generado al
arrancar. Para Claude Code:

```sh
claude mcp add --transport http ndbstudio http://127.0.0.1:3737/mcp \
  --header "Authorization: Bearer <token>"
```

Cada llamada usa la base que esté abierta en ese momento en el workbench.

### Servidores MCP externos para el modo agéntico

Los servidores se declaran a mano en `~/.ndstudio/lab.json`. La interfaz web
solo puede listarlos, conectarlos y desconectarlos; nunca agregar uno.

```json
{
  "mcp_servers": {
    "files": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/docs"] },
    "remote": { "url": "https://mcp.example.com/mcp", "bearer_token_env": "EXAMPLE_MCP_TOKEN" }
  }
}
```

Cuando marcas un servidor en el laboratorio, sus herramientas se ofrecen al
modelo como `mcp__<servidor>__<herramienta>`.

## TUI

`:lab` abre el laboratorio a pantalla completa; `:lab <comando>` lo abre y
ejecuta el comando. Usa el mismo servicio que la web: las mismas corridas
guardadas, los mismos proveedores y el mismo `lab.json` de MCP. Las escrituras
(embeddings, índices, comunidades, reportes) se anotan en el timeline y
actualizan el panel de esquema.

| Tecla | Acción |
|---|---|
| `i` o `/` | escribir la pregunta (Enter pregunta) |
| `r` / Enter | preguntar con los modos marcados |
| Tab | Question → Modes → Runs → Detail |
| espacio | marcar o desmarcar un modo |
| `m` / `e` | elegir el modelo de chat / embeddings |
| `1`–`5`, `h`/`l` | Answer, Trace, Context, Seeds, Tools |
| `g` | abrir el nodo elegido en el panel Graph |
| `H` | corridas guardadas de esta base |
| `?` | ayuda con todos los comandos |
| `q` / Esc | volver al editor (el laboratorio conserva su estado) |

Comandos (`:` dentro del laboratorio): `ask`, `model`, `modes`, `set`,
`prep embed|fulltext|communities|reports`, `mcp`, `mcp serve [dirección]`,
`mcp stop`, `eval [list]`, `eval run <conjunto> [full]`, `eval show <conjunto>`,
`eval add <conjunto>`, `history`, `status`, `consent`. `eval run` es solo
recuperación salvo que se agregue `full`; al terminar muestra la matriz (Esc
la cierra).

`mcp serve` levanta un servidor MCP de solo lectura en loopback (por defecto
`127.0.0.1:3738`) con un token nuevo, y muestra el comando para Claude Code.
Antes de mandar algo a un modelo remoto, la TUI pide permiso una vez por
sesión (y/n).

## Seguridad

- `/api/lab/*` solo responde a un `Host` loopback y a peticiones con el mismo
  origen que el workbench.
- `/mcp` exige el token bearer. Además, rmcp rechaza cualquier `Host` que no
  sea loopback.
- La herramienta `nql_query` analiza la sentencia y solo ejecuta lecturas. Si
  no puede analizarla, la rechaza. También rechaza `export … to` a una ruta.
- Cerrar el proyecto (o abrir o borrar uno) detiene el trabajo del lab que lo
  usa, así que la base se puede volver a abrir enseguida. Las corridas y las
  evaluaciones se descartan y no se guardan; los embeddings y los reportes
  paran entre elementos y conservan lo que ya escribieron. Crear un índice
  full-text o las comunidades es una sola llamada al motor: termina primero.
  No se agrega nada a la línea de tiempo de un proyecto abierto mientras tanto.

## Referencias

- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused
  Summarization*, arXiv:2404.16130: reportes de comunidad y map-reduce global.
- Gutiérrez et al., *HippoRAG*, arXiv:2405.14831: Personalized PageRank sobre
  un grafo para recuperación.
- Traag, Waltman, van Eck, *From Louvain to Leiden*, Sci. Rep. 9, 5233 (2019),
  doi:10.1038/s41598-019-41695-z.
- El conjunto de herramientas de solo lectura sigue el diseño de
  `nopaldb-mcp` (MPL-2.0).
