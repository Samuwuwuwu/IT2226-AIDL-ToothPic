# ToothPic frontend

Run `start-dev.bat` from the repository root. The Vite development server proxies `/api` to the local FastAPI service. Use `npm run build` from this directory for TypeScript and the production bundle.

- Home opens a question, report upload, or the latest activity. The raised Camera action opens the focused screening entry. Photo screening is currently unavailable.
- Explore opens report review and starts editable questions about dental concerns, treatments, and oral care.
- Records shows reports before chats and supports filtering and search. Report detail shows findings and their PDF page numbers. Open a finding to draft a question in the report's existing conversation.
- Me saves reading size in the browser and can delete the local conversation history and attached reports after confirmation.
- In a conversation, **Conversation options** and **Run inspector** show agent runs in development.

React Router owns paths and archive filters. TanStack Query owns saved data. The Care workspace handles live response state and cancellation. API requests and event decoding live in `src/services/api.ts`.

The runtime palette and spacing are in `src/styles/global.css`. `src/app/theme.ts` configures Mantine. See the root `PRODUCT.md` and `DESIGN.md` for design context.
