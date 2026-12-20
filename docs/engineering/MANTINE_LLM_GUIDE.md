# Mantine LLM guide

Use this guide for ToothPic UI work. The web app uses Mantine v9 as declared in
[package.json](../../apps/web/package.json). Check the installed version before
using component APIs.

## Documentation

- Start with the official [LLM documentation index](https://mantine.dev/llms.txt).
  Open the relevant component or hook Markdown page for props, examples and
  accessibility guidance. The [full documentation](https://mantine.dev/llms-full.txt)
  is also available when a tool needs a single file.
- Follow [DESIGN.md](../../DESIGN.md) and the [frontend notes](../../apps/web/README.md).
  Reuse the theme, Styles API variants, design tokens and shared controls in
  `apps/web/src/app/` and `apps/web/src/styles/`.
- Keep feature CSS focused on layout. Use the existing shared controls and
  keyboard focus and reduced-motion conventions.

## Optional documentation tools

Mantine's [MCP server](https://www.npmjs.com/package/@mantine/mcp-server) can
search the official docs. To add it to Codex locally, run
`codex mcp add mantine -- npx -y @mantine/mcp-server`. Other MCP clients can use
this server configuration.

```json
{
  "mcpServers": {
    "mantine": {
      "command": "npx",
      "args": ["-y", "@mantine/mcp-server"]
    }
  }
}
```

The [Mantine skills](https://github.com/mantinedev/skills) cover forms,
comboboxes and custom components. This repository already lists the matching
skills for agents that support them. Use the relevant skill when the task fits.
