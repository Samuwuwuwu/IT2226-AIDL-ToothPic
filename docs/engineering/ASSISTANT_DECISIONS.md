# Assistant design decisions

| Decision | Reason and limits |
| --- | --- |
| One bounded agent loop | A single tool contract keeps the prototype understandable. Defaults cap completions, tool attempts, tokens and elapsed time. |
| Configurable provider adapter | The OpenAI-compatible adapter supports streaming and tools. Provider-specific options remain on the server. See [endpoint setup](LLM_PROVIDERS.md). |
| Lexical retrieval by default | On five labelled queries, recall@3 was 0.80 lexical, 0.60 dense and 0.50 hybrid. This small fixture set needs independent expansion. |
| Extract report findings locally | Page-anchored findings reduce the text sent to the model and let users inspect the source. PDF support is limited to recognised layouts. |
| SQLite and streamed responses | Local persistence and POST event streams support reopening, cancellation and trace inspection. History is bounded. |

The assistant provides educational explanations. Fee estimates, clinic search
and photo findings in the assistant remain unimplemented. See the
[architecture](../ARCHITECTURE.md) for the current boundaries.
