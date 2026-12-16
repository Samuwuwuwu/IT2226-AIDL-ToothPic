# ToothPic frontend

Run `start-dev.bat` from the repository root. The Vite development server proxies `/api` to the local FastAPI service. Use `npm run build` from this directory for TypeScript and the production bundle.

- Home opens a question, report upload, or the latest activity. The raised Camera action opens the focused screening entry. Photo screening is currently unavailable.
- Explore opens report review and starts editable questions about dental concerns, treatments, and oral care.
- Records shows reports before chats and supports filtering and search. Report detail shows findings and their PDF page numbers. Open a finding to draft a question in the report's existing conversation.
- Me saves reading size in the browser and can delete the local conversation history and attached reports after confirmation.
- In a conversation, **Conversation options** and **Run inspector** show agent runs in development.

React Router owns paths and archive filters. TanStack Query owns saved data. The Care workspace handles live response state and cancellation. API requests and event decoding live in `src/services/api.ts`.

Soft Dimensional Minimalism is documented in the root `DESIGN.md`. The neutral and spacing ramps and semantic control tokens live in `src/styles/tokens.css`. Shared row and disclosure layout lives in `src/styles/global.css`. Use `Disclosure` for expandable list rows. Onest is served locally using the Latin and Latin Extended variable fonts from Fontsource 5.3.2 with the included SIL Open Font License. Browsers synthesize italics from the upright face. The Mantine Styles API variants live in `src/app/theme.ts` and `src/app/Theme.module.css`. Use `ConfirmDialog` for destructive confirmations.

Use Mantine's `xs`, `sm`, `md`, `lg` and `xl` size and spacing ramps. Shared button variants are `filled`, `hero`, `default`, `light`, `subtle` and `danger`. The `filled` and `hero` variants share the bright face and white text. Reserve `hero` for large entry actions. The Styles API maps variants to classes in the theme.

Shared controls trim label leading where supported and center block SVGs. Pointer focus leaves fields unchanged. Keyboard focus remains visible through the input mode tracked by `AppShell`. Motion uses shared press timing and overlay transitions, with reduced-motion support. The app shell coordinates the conversation viewport and navigation space while the keyboard is open.

Keep feature CSS focused on layout and unique illustrations. Use the theme for control appearance and states, and the shared list and disclosure styles for repeated rows. Record current visual checks and limitations in `docs/FRONTEND_AUDIT.md`.
