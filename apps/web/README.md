# ToothPic frontend

Run `start-dev.bat` from the repository root. The Vite development server proxies `/api` to the local FastAPI service. Use `npm run build` from this directory for TypeScript and the production bundle.

- Home links to Scan, Care, and report upload. Scan shows the current availability of photo screening.
- Care starts or resumes a conversation. In development, use **Conversation options** and **Run inspector** to inspect actual agent runs.
- Records lists conversations and currently attached reports. Report detail shows the findings and their PDF page numbers. Open a finding to draft a question in the report's existing conversation.

React Router owns paths and archive filters. TanStack Query owns saved data. The Care workspace handles live response state and cancellation. API requests and event decoding live in `src/services/api.ts`.

The runtime palette and spacing are in `src/styles/global.css`. `src/app/theme.ts` configures Mantine. See the root `PRODUCT.md` and `DESIGN.md` for design context.
