# Laboratorio GraphRAG (web)

El laboratorio es una pestaña del workbench web para probar generación
aumentada con recuperación sobre la base abierta. Eliges un modelo, haces una
pregunta, comparas estrategias de recuperación lado a lado y ves qué nodos le
llegaron al modelo.

Va detrás de la feature `lab` de cargo, apagada por defecto:

```sh
cargo run --features lab -- --web ruta/al/grafo.db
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

Los modelos de razonamiento (qwen3, deepseek-r1…) gastan tokens pensando antes
de responder. Si una corrida dice que el modelo se detuvo en el límite de
tokens, sube "max tokens".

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

## Seguridad

- `/api/lab/*` solo responde a un `Host` loopback y a peticiones con el mismo
  origen que el workbench.
- `/mcp` exige el token bearer. Además, rmcp rechaza cualquier `Host` que no
  sea loopback.
- La herramienta `nql_query` analiza la sentencia y solo ejecuta lecturas. Si
  no puede analizarla, la rechaza. También rechaza `export … to` a una ruta.
- Una corrida larga mantiene la base en uso hasta que termina. Mientras tanto,
  reabrir el mismo proyecto falla con un error de "ya está abierta".

## Referencias

- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused
  Summarization*, arXiv:2404.16130: reportes de comunidad y map-reduce global.
- Gutiérrez et al., *HippoRAG*, arXiv:2405.14831: Personalized PageRank sobre
  un grafo para recuperación.
- Traag, Waltman, van Eck, *From Louvain to Leiden*, Sci. Rep. 9, 5233 (2019),
  doi:10.1038/s41598-019-41695-z.
- El conjunto de herramientas de solo lectura sigue el diseño de
  `nopaldb-mcp` (MPL-2.0).
