# Guía completa de GRAIL — de cero a la arquitectura

> **GRAIL** = *Graph RAG with Advanced Integrations and Learning*.
> Repo: `CAMARA-CHILENA-INTELIGENCIA-ARTIFICIAL/GRAIL` · Licencia MIT · Python ≥3.10 · Estado: **Alpha (v0.1.7)**.
> Autor: Benjamín González Guerrero (Nirvai / Nirvana), publicado bajo la Cámara Chilena de IA.

Esta guía está pensada para tu proyecto de **chatbot + buscador con GraphRAG**. Va desde los conceptos base hasta la arquitectura interna del repositorio, y termina con un análisis honesto de ventajas y desventajas para que decidas si te conviene adoptarlo.

---

## Parte 1 — Conceptos base (los ladrillos)

Antes de entender GRAIL hay que dominar seis ideas. Si ya las manejas, salta a la Parte 2.

### 1.1 LLM, tokens y "contexto"
Un **LLM** (modelo de lenguaje grande, como GPT o Claude) recibe texto de entrada (el *prompt*) y produce texto. Tiene un límite de cuánto texto puede "leer" de una vez: la **ventana de contexto**, medida en **tokens** (fragmentos de palabra; ~0,75 palabras por token). No puedes meterle 500 páginas de golpe, y aunque pudieras, sería caro y el modelo "se pierde" entre tanto texto. De ahí nace el problema que resuelve todo lo demás.

### 1.2 RAG (Retrieval-Augmented Generation)
La idea central de RAG: en vez de meter todo el corpus al modelo, **primero recuperas** solo los fragmentos relevantes a la pregunta y **luego generas** la respuesta con esos fragmentos como apoyo. Esto reduce costo, evita alucinaciones y permite citar fuentes. Un sistema RAG tiene dos mitades: *indexación* (preparar los documentos una vez) y *consulta* (responder preguntas muchas veces).

### 1.3 Embeddings y búsqueda vectorial
Un **embedding** es convertir un texto en un vector de números (por ejemplo, 1024 dimensiones) tal que textos con significado parecido quedan **cerca** en ese espacio. Así, para "recuperar lo relevante", conviertes la pregunta en vector y buscas los vectores más cercanos. Esa búsqueda por cercanía se hace en una **base de datos vectorial** (FAISS, LanceDB, ChromaDB…). La métrica típica es la **similitud coseno** (el ángulo entre vectores).

Esto es el **RAG clásico o "vanilla"**: partes tus documentos en *chunks* (trozos), embebes cada chunk, y en consulta traes los chunks más cercanos. Funciona bien para "¿dónde dice X?", pero **falla** cuando la respuesta exige conectar información dispersa en varios documentos, o entender relaciones ("¿cómo se compara la ley A con la ley B?").

### 1.4 Grafo de conocimiento (Knowledge Graph)
Un **grafo** son **nodos** (entidades: personas, organizaciones, tecnologías, leyes, conceptos…) conectados por **aristas** (relaciones: "Acme *eligió* Postgres", "la ley 21.250 *regula* el tratamiento oncológico"). En vez de ver el texto como una bolsa de chunks sueltos, lo ves como una red de hechos conectados. Esto permite "caminar" por relaciones y responder preguntas que cruzan fuentes.

### 1.5 GraphRAG
**GraphRAG** = RAG donde la capa de recuperación no es solo "chunks parecidos", sino un **grafo de entidades y relaciones extraído por un LLM** a partir del texto. La idea la popularizó Microsoft Research en 2024. El pipeline típico:

1. Partir documentos en chunks.
2. Pedirle a un LLM que **extraiga entidades y relaciones** de cada chunk.
3. Unir todo en un grafo.
4. Detectar **comunidades** (grupos densamente conectados) en el grafo.
5. Pedirle al LLM que escriba un **resumen ("reporte") de cada comunidad**.

Con eso puedes hacer dos tipos de pregunta: **locales** ("¿quién es X?", vas a los nodos cercanos) y **globales/temáticas** ("¿cuáles son los grandes temas?", usas los reportes de comunidad).

### 1.6 Comunidades y el algoritmo de Leiden
Para agrupar el grafo en comunidades, GraphRAG usa **Leiden** (una mejora del algoritmo de Louvain): detecta clústeres de nodos que están más conectados entre sí que con el resto, y lo hace de forma **jerárquica** (comunidades dentro de comunidades). GRAIL usa la librería `graspologic` para esto. Cada comunidad recibe un resumen escrito por el LLM; esos resúmenes son la "vista de pájaro" del corpus.

### 1.7 "Agentic" / búsqueda con agente
Un **agente** es un LLM al que le das **herramientas** y lo dejas decidir, en un bucle, cuáles usar y en qué orden para responder. En GRAIL, el modo `agent` es un LLM que, ante una pregunta, elige entre las otras estrategias de búsqueda (local, cascade, global, document), las ejecuta, y sintetiza. Es más lento y caro, pero más potente en preguntas multi-paso o comparativas.

---

## Parte 2 — Qué es GRAIL y qué problema resuelve

GRAIL es una **librería open-source de Python** que implementa GraphRAG, pero con una tesis distintiva:

> **Un solo motor de grafo, dos caminos de escritura.** El mismo esquema de datos y el mismo código de búsqueda sirven para dos casos de uso completamente distintos.

### Los dos modos

**Modo "base de conocimiento" (knowledge_base).** El clásico: apuntas GRAIL a una carpeta de documentos (`.txt`, `.md`, `.pdf`, `.docx`, código), corres `grail index`, y consultas. Un LLM extrae el grafo automáticamente. Es el modo para tu **buscador y tu chatbot sobre documentos**.

**Modo "memoria agéntica" (memory).** Aquí GRAIL vive *dentro* de un agente (Claude Code, Codex, OpenCode…) y actúa como su **memoria de largo plazo**. El agente escribe observaciones, entidades y relaciones **directamente** (sin paso de extracción por LLM, porque el agente ya sabe qué quiso decir). GRAIL mantiene el grafo coherente y consultable. Las carpetas bajo `memories/` funcionan como comunidades.

Lo importante: **ambos modos producen los mismos artefactos** (archivos parquet + índice vectorial + grafo NetworkX) y **comparten todos los modos de búsqueda**. Solo cambia *cómo se escribe* el grafo. Puedes incluso correr los dos caminos contra el mismo proyecto a la vez.

Para tu proyecto (chatbot + buscador) el modo relevante es **knowledge_base**. El modo memoria es interesante si más adelante quieres que un agente recuerde interacciones.

---

## Parte 3 — La arquitectura del repositorio

GRAIL es "library-first": la CLI es solo un envoltorio delgado sobre la API de Python. La clase orquestadora es `GRAIL` en `grail/core.py`, que "cablea" todas las piezas: `Config → Storage → clientes LLM/Embeddings → Prompts → etapas de indexación → etapas de consulta`.

### 3.1 Mapa de módulos (carpeta `grail/`)

| Módulo | Responsabilidad |
|---|---|
| `core.py` | Orquestador `GRAIL`. Expone `index()`, `search()`, `append/edit/delete`, `status()`. Es la API que usan la CLI y los usuarios Python. |
| `config.py` | Todo el esquema de configuración con Pydantic (`Config` y sub-configs: `LLMConfig`, `EmbeddingsConfig`, `IndexingConfig`, `CommunityConfig`, `SearchConfig`, `MemoryConfig`, `StorageConfig`, `VectorStoreConfig`…). |
| `schemas.py` | El **modelo de datos**: `Entity`, `Relationship`, `Covariate` (claims), `SearchResult`, y clases base de contexto. |
| `indexing/` | El pipeline de construcción del grafo (ver 3.3). |
| `query/` | Los seis modos de búsqueda (ver Parte 4). |
| `memory/` | El camino de escritura agéntica: `project.py` (`MemoryProject`), `consolidate.py`, `analyses/` (alias, densidad de aristas, división de carpetas, membresía), `proposals.py`. |
| `llm/` | Capa de proveedores: `providers.py` (endpoints), `wrapper.py`, `embeddings.py`, `reranker.py`, `cost.py` (tracking honesto de costos), `cache.py`. |
| `vectorstores/` | Backends vectoriales intercambiables: `faiss.py`, `lancedb.py`, `chroma.py` (todos heredan de `base.py`). |
| `storage/` | Persistencia: `local.py` y `s3.py` (heredan de `base.py`). |
| `prompts/` | Los 10 prompts del sistema, cada uno un módulo Python **sobrescribible** (`builtin/`). |
| `cli/` | La CLI con Typer (`grail init/index/query/chat/ui/consolidate/...`). |
| `mcp/` | Servidor MCP (Model Context Protocol) — expone GRAIL como herramientas para agentes. |
| `apps/` | Dos UIs de referencia: `cli_chat/` (terminal, con Textual) y `chat/` (FastAPI + React). |
| `export/` | Exportar el grafo a `neo4j`. |
| `viz/` | Visualización web del grafo (TypeScript). |
| `reporting/` | Reportes de progreso enriquecidos (Rich). |

### 3.2 El modelo de datos (los "artefactos")

Todo termina en archivos **parquet** (formato columnar eficiente) más un índice vectorial y un grafo. Las tablas clave:

- **`documents.parquet`** — un registro por archivo fuente, con metadatos (y frontmatter YAML si existe).
- **`text_units.parquet`** — los *chunks* (por defecto 2000 tokens, 50 de solape), cada uno con **procedencia** (punteros al archivo de origen). Esto permite **citas reales**.
- **`entities.parquet`** — las entidades: `id`, `title` (nombre), `type`, `description`, `community`, embedding, grado en el grafo, y punteros a los text_units y documentos donde aparecen.
- **`relationships.parquet`** — las aristas: `source`, `target`, `description`, `weight`, y opcionalmente un `relationship_type` tipado.
- **`communities.parquet`** — el resultado de Leiden (grupos jerárquicos).
- **`community_reports.parquet`** — los resúmenes narrativos que escribe el LLM por comunidad.
- **Índice vectorial** (FAISS por defecto) — para búsqueda por similitud.
- **Grafo NetworkX** — para caminar relaciones.

Que todo sea parquet + FAISS + NetworkX (formatos abiertos y estándar) es una decisión importante: **no quedas encerrado** en una base de datos propietaria; puedes inspeccionar o reusar los datos con pandas.

### 3.3 El pipeline de indexación (modo KB), paso a paso

Esto es lo que ocurre cuando corres `grail index`:

1. **Preprocess** (`preprocess.py`) — PDF y DOCX se convierten a markdown (usa `pypdf` y `python-docx`, sin dependencias de Java/Node).
2. **FileLoader** (`loader.py`) — parte el texto en chunks y guarda la procedencia (qué archivo, qué posición). Si hay frontmatter YAML, lo extrae.
3. **EntityRelationshipExtractor** (`entities_relationships.py`) — el corazón. En **una sola llamada LLM por chunk** extrae: entidades + relaciones + descripciones + **2-3 preguntas de recuperación anticipadas** por entidad. Ese último punto es una innovación: cada entidad guarda "qué preguntas la buscarían", lo que mejora el emparejamiento semántico y **cross-lingual** (útil si mezclas español e inglés).
4. **Deduplicación** (`entity_dedup.py`) — fusiona entidades duplicadas (umbral de similitud 0.90 por defecto).
5. **SummarizeExtractor** (`summarize_descriptions.py`) — condensa descripciones cuando una entidad aparece muchas veces.
6. **Leiden** (`leiden.py`, `communities.py`) — detección jerárquica de comunidades + merge con DBSCAN.
7. **CommunityReportGenerator** (`community_reports.py`) — el LLM escribe un reporte por comunidad, con corrección automática de JSON si el modelo se equivoca en el formato.
8. **Embedder** — se generan los embeddings y se llena el índice vectorial.

Notas de diseño relevantes:
- **Extracción de un solo paso**: muchos sistemas hacen pasadas separadas para entidades, relaciones y descripciones. GRAIL lo hace en una sola llamada por chunk → **menos round-trips = menos costo y tiempo**.
- **Tipos de entidad y de relación configurables**: puedes fijar un vocabulario (`entity_types`, `relationship_types`), dejar que el LLM los descubra (`discover_entity_types`), o permitir tipos libres. Las relaciones tipadas (`REGULATES`, `FUNDS`, `CHOSE`…) tienen tres modos: desactivado, libre, o vocabulario restringido.
- **Actualizaciones incrementales** (`incremental_community.py`): `append`/`edit`/`delete` re-extraen **solo** los text_units afectados. Un *scheduler* por ratio de cambio (umbral 0.3) decide si recomputar comunidades sin rehacer todo. Esto es clave para un sistema en producción que crece con el tiempo.

---

## Parte 4 — Los seis modos de búsqueda

Todos devuelven la misma forma (`SearchResult`), y todos funcionan sobre ambos modos de escritura.

| Modo | Ideal para | Cómo funciona | ¿Usa LLM? |
|---|---|---|---|
| **local** | Conceptos/entidades nombradas ("¿quién/qué es X?") | Embebe la consulta → top-k entidades similares → arma contexto (text_units, relaciones, reportes) → responde. | Sí |
| **cascade** | Preguntas factuales, detalles específicos | Compuerta por entidades **+ rescate de texto por BM25/coseno** → ranking combinado → responde. Resuelve el clásico "hueco" de GraphRAG donde el hecho vive en un chunk sin entidad extraída. | Sí |
| **global** | Preguntas amplias/temáticas | Map-reduce sobre los reportes de comunidad; reduce jerárquico si supera ~100K tokens. | Sí |
| **document** | Preguntas sobre un solo archivo | Acota la recuperación a un documento (`-d archivo.pdf`). | Sí |
| **agent** | Preguntas multi-paso/comparativas | Bucle de tool-calling: el LLM elige 1-3 de los modos anteriores por pregunta, con síntesis forzada si se agotan las iteraciones. | Sí |
| **recall** | "Replay" de memoria ("¿qué dijimos la semana pasada sobre X?") | **Filtro puro de pandas** sobre `observed_at`/`category`/`tag`/`entity`/`confidence`. **Cero costo LLM, cero embedding.** Se combina con otros modos como modificador. | **No** |

**Truco de la doc para local/cascade:** estructura la consulta como `[QUIÉN lo hace] + [QUÉ es el proceso] + [TÉRMINOS específicos de las descripciones de entidad]`. Empareja los embeddings de entidad ~3× mejor que una consulta de solo palabras clave.

Para tu **buscador**: `cascade` es probablemente tu caballo de batalla (precisión factual con rescate de texto). Para tu **chatbot** conversacional: `agent` da las mejores respuestas en preguntas complejas, y `global` para "resúmeme de qué trata todo esto".

---

## Parte 5 — Backends intercambiables (flexibilidad)

Una de las mayores fortalezas prácticas: casi todo es enchufable con un cambio de una línea en config.

- **Endpoints LLM** (11 de fábrica): OpenAI, Anthropic, DeepInfra, Together, Groq, OpenRouter, **Ollama** (local), vLLM, SGLang, LM Studio, `local`. Puedes añadir el tuyo en `endpoints.yaml`. Además puedes usar **modelos distintos por etapa** (uno barato para extraer, el bueno para sintetizar).
- **Vectores**: FAISS (por defecto, coseno), LanceDB, ChromaDB.
- **Storage**: local o S3.
- **Reranker** opcional (`sentence-transformers`) para reordenar resultados.
- **Export** a Neo4j si quieres visualizar/consultar el grafo con herramientas de grafos maduras.

Que soporte **Ollama/vLLM/LM Studio** significa que puedes correr **todo local, sin costo por token y sin enviar datos a terceros** — importante si tu corpus es sensible (legal, salud, interno).

---

## Parte 6 — Cómo empezar (práctico)

```bash
git clone https://github.com/CAMARA-CHILENA-INTELIGENCIA-ARTIFICIAL/GRAIL.git
cd GRAIL
uv venv --python 3.12
uv pip install -e ".[dev]"        # añade ",s3" para S3, ",ui" para el chat web, ",faiss", ",chroma"...

cp .env.example .env              # pon tus API keys (OPENAI_API_KEY, DEEPINFRA_API_KEY, ...)
```

Flujo de base de conocimiento (tu caso):

```bash
uv run grail init ./mi-kb --name mi-kb --template low_cost_setup   # plantilla con defaults económicos (DeepInfra)
# copia tus .txt/.md/.pdf/.docx a ./mi-kb/input/
uv run grail index ./mi-kb                                          # construye el grafo

uv run grail query ./mi-kb "¿Cuáles son los temas principales?"  --mode global
uv run grail query ./mi-kb "¿Qué dosis cita el protocolo X?"      --mode cascade
uv run grail query ./mi-kb "Compara tratamiento temprano vs avanzado" --mode agent

uv run grail chat ./mi-kb     # chatbot en terminal (TUI)
uv run grail ui   ./mi-kb     # chatbot web (FastAPI+React) en http://127.0.0.1:8765
```

Desde Python (para integrarlo en tu app):

```python
import asyncio
from grail import GRAIL, load_config

async def main():
    grail = GRAIL.from_config(load_config("./mi-kb"))
    await grail.index()
    ans = await grail.search("¿Cuáles son los temas principales?", mode="global")
    print(ans.response)
    print(grail.cost_tracker.render_total_cost())   # cuánto costó

asyncio.run(main())
```

**El mayor palanca de calidad, según la propia doc, es el *prompt tuning*.** Los 10 prompts (extracción de entidades, reporte de comunidad, búsqueda local, etc.) son módulos Python que puedes sobrescribir para adaptarlos a tu dominio (por ejemplo, forzar español, definir tipos de entidad de tu área, o afinar la voz del asistente).

---

## Parte 7 — Ventajas (por qué te podría servir)

1. **Encaja de lleno con tu proyecto.** Es literalmente "chatbot + buscador sobre GraphRAG", con dos UIs de referencia ya hechas (terminal y web) que embeben la librería. Tienes de dónde partir.
2. **Seis modos de búsqueda**, no uno. Puedes elegir precisión (cascade), amplitud (global), o razonamiento multi-paso (agent) según la pregunta.
3. **`cascade` resuelve el punto débil clásico de GraphRAG** (hechos que quedan en chunks sin entidad), combinando grafo + BM25/coseno.
4. **Agnóstico de proveedor y de backend.** Cambias de OpenAI a un modelo local (Ollama/vLLM) con una línea. Esto te da control de costo y privacidad, y evita el *vendor lock-in*.
5. **Formatos abiertos** (parquet + FAISS + NetworkX). Tus datos son inspeccionables y portables; puedes exportar a Neo4j.
6. **Actualizaciones incrementales.** No hay que reindexar todo cuando agregas o cambias un documento — importante para un sistema vivo.
7. **Procedencia a nivel de archivo → citas reales.** Cada respuesta puede apuntar al documento fuente. Crucial para confianza en un buscador serio.
8. **Tracking de costo honesto.** Distingue precio `complete`/`partial`/`undefined` y no reporta "$0.00" falso cuando no conoce el precio. Sabes lo que gastas.
9. **Extracción de un solo paso + preguntas anticipadas por entidad**: menos llamadas LLM (más barato/rápido) y mejor emparejamiento, incluido cross-lingual (útil para español/inglés).
10. **Prompts totalmente personalizables** — la palanca principal para adaptarlo a tu dominio.
11. **MIT + library-first + skill/MCP.** Licencia permisiva, API limpia, e integración lista con agentes (Claude Code, Codex, OpenCode) vía skill y servidor MCP.
12. **Benchmark interno favorable** en un corpus de leyes oncológicas chilenas (4.80 vs 4.14/5 frente a un RAG-agente), con ventaja marcada en preguntas cross-source, comparativas y de síntesis global — exactamente donde el grafo aporta.

## Parte 8 — Desventajas y riesgos (lo que debes sopesar)

1. **Madurez: es Alpha (v0.1.7), "Development Status :: 3 - Alpha".** API puede cambiar, puede haber bugs, y no hay garantía de estabilidad ni de mantenimiento a largo plazo. Para producción, ánclalo a una versión y prueba a fondo.
2. **Proyecto de un solo autor / comunidad pequeña.** El *bus factor* es alto. Menos revisores, menos issues resueltos rápido, documentación que puede ir por delante o por detrás del código. Evalúa si estás dispuesto a leer el código tú mismo.
3. **Costo de indexación con LLM.** Construir el grafo llama al LLM **por cada chunk** (y por comunidad). En un corpus grande, la indexación inicial puede ser cara y lenta. Mitigable con modelos baratos/locales por etapa, pero es un costo real que el RAG vanilla no tiene.
4. **Complejidad operativa mayor que RAG vanilla.** Más piezas móviles (grafo, comunidades, Leiden, múltiples backends, prompts). Más potente, pero más superficie para configurar, depurar y mantener. Si tu caso es "buscar en 50 PDFs y responder", quizá un RAG simple te baste y GraphRAG sea sobre-ingeniería.
5. **La calidad depende fuertemente del *prompt tuning* y del modelo de extracción.** Un modelo débil extrae un grafo pobre y toda la calidad se degrada. La propia doc admite que el prompt tuning es "la mayor palanca" — es decir, requiere trabajo de afinado, no es *plug-and-play* óptimo.
6. **Benchmark limitado.** La evidencia pública es un corpus interno pequeño (~58 páginas, 30 preguntas) diseñado por los mismos autores. Los benchmarks externos estándar (GraphRAG-Bench, LongMemEval) están en *roadmap*, no ejecutados. Verifícalo con **tus** datos antes de confiar en los números.
7. **Sin garantías de seguridad/privacidad "enterprise".** Si usas endpoints en la nube, tus documentos salen a terceros. Para datos sensibles tendrás que ir 100% local (posible, pero es config y hardware tuyos).
8. **Latencia en modo agent.** El bucle de agente hace varias llamadas LLM (~25 s por pregunta en su benchmark). Para un chatbot con expectativa de respuesta instantánea, tendrás que balancear modo vs. velocidad (o usar cascade/local para lo rápido).
9. **Dependencias pesadas.** `graspologic`, `lancedb`, `faiss`, `torch` (vía sentence-transformers si usas reranker/embeddings locales)… El entorno es grande; cuida la reproducibilidad.

---

## Parte 9 — Recomendación para tu proyecto

Para un **chatbot + buscador** sobre un corpus documental, GRAIL es una opción **muy alineada** y con más batería incluida que armar GraphRAG desde cero. Un camino sensato:

1. **Prueba de concepto** con un subconjunto real de tus documentos (no el corpus completo). Usa la plantilla `low_cost_setup` o modelos locales para no gastar de más en la indexación inicial.
2. **Compara modos** con tus preguntas reales: mide `cascade` vs `global` vs `agent` en calidad, costo y latencia. Anota cuál sirve para el buscador (precisión) y cuál para el chatbot (conversación).
3. **Afina prompts y tipos de entidad** a tu dominio (español, tu vocabulario). Aquí está la mayor ganancia de calidad.
4. **Decide el backend**: nube (rápido de arrancar) vs local con Ollama/vLLM (privacidad y costo cero por token) según la sensibilidad de tus datos.
5. **Fija la versión** (`graphgrail==0.1.7` o la que valides) por ser Alpha, y ten un plan B (fallback a RAG vanilla) para las preguntas donde el grafo no aporte.
6. Si en el futuro sumas un agente que "recuerde" conversaciones, el **modo memoria** te queda gratis sobre el mismo motor.

En una frase: **potente y bien diseñado para exactamente tu caso, pero joven (Alpha) y con costo/complejidad de indexación** — valídalo con tus propios datos y prepárate para leer código y afinar prompts.

---

### Enlaces útiles
- Repo: https://github.com/CAMARA-CHILENA-INTELIGENCIA-ARTIFICIAL/GRAIL
- Documentación oficial (tutoriales, conceptos con analogías, referencia CLI/SDK, ES+EN): https://grail-docs.vercel.app/
- Paquete en PyPI: `pip install graphgrail` (el nombre de import sigue siendo `grail`)
- Concepto de GraphRAG (origen): Microsoft Research, "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" (2024)
