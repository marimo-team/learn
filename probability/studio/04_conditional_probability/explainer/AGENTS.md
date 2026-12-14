# HTML starter instructions

Follow the `marimo-studio` skill for notebook ownership, projection selection,
view lifecycle, and validation. This file covers the browser-native project
supplied by this starter.

## Project intent

Keep this section current with the user's audience, analytical goal, concrete
project details, aesthetic direction, interaction priorities, and approved
library or framework preferences. Preserve decisions that should guide later
agents.

- Audience: students in the marimo learn probability course who are learning
  about conditioning for the first time.
- Analytical goal: conditioning moves you into a smaller universe. Once F is
  known, F becomes the whole sample space, and P(E | F) is the share of that
  universe where E also happens.
- Project details:
  - The notebook's cells appear in reading order. The Venn diagram
    (`venn_figure`) is next to its `explanation` on wide screens. The worked
    examples are tiles: four in a two-column grid, a full-width tile for the
    error cases, and a tile for the college admissions example at the end. On
    screens 960px wide or narrower, everything becomes a single column in
    reading order.
  - Every word and number comes from the notebook. Each tile places one
    hidden `*_explanation` cell from the end of the notebook. It uses the
    example's code comments for E and F, the formula from the definition, and
    the example's inputs, and reads the answer from the example's variable.
    This is because without some of the code comment context, the example is
    very unclear. One cell per example keeps a failure limited to its own
    tile. Keep analytical prose in notebook cells.
- Aesthetic direction: marimo's DESIGN.md tokens, PT Sans text and Lora
  headings to match the notebook, the Venn diagram's light green for F as the
  tile accent, and light and dark color schemes.
- Interaction priorities: the page is static.

## Use the supplied Studio integration

`index.html` places the notebook's named cells, the Venn diagram's two outputs,
and the six `*_explanation` outputs by name. Keep, reorder, group, or replace
those hosts as the page design develops. Cell and variable names remain stable
Studio targets for the notebook.

The starter defines `observeMarimoValue` inside the `index.html` module script.
Keep it inline or move it to a JavaScript file referenced directly from the
entry document. Use it when page JavaScript consumes a notebook value or eager
dataframe. Keep the corresponding `mo-value` host in authored HTML so Studio
can inspect and authorize its selector. Group hosts that only feed page code in
a hidden container. Lens selects the parent of a hidden host, so a host placed
directly in `#app-shell` makes the whole page one selection target.

```html
<div hidden>
  <span id="rows-data" hidden mo-value="rows"></span>
</div>
```

```js
const source = document.querySelector("#rows-data");
if (source) {
  const stop = observeMarimoValue(source, {
    onValue: (rows) => renderRows(rows),
    onError: (error) => renderError(error.message),
  });
  window.addEventListener("pagehide", stop, { once: true });
}
```

Eager dataframes arrive as a shared Flechette `Table`. Use
[https://github.com/uwdata/flechette](https://github.com/uwdata/flechette) as
the table API reference. Treat the table as immutable. Keep data columnar with
`getChild()`, `select()`, and `toColumns()`. Call `toArray()` when browser code
needs row objects.

## Add dependencies

The page has no script dependencies. Its only external resources are the PT
Sans and Lora fonts, loaded as stylesheets from jsDelivr (Fontsource). They
need browser network access and a content security policy that allows
jsDelivr for `style-src` and `font-src`. Without them, the page falls back to
system fonts and stays readable. Styles are plain CSS in `index.html`.

To add a browser dependency, reference its URL from `index.html`. Import
browser-ready ESM modules at the top of the module script, from a versioned
URL:

```js
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";
```

## Work within the HTML project

- Keep the document structure and projection hosts in `index.html`.
- Keep styles and browser behavior inline for a compact page, or reference CSS
  through `<link rel="stylesheet">` and JavaScript through `<script src>`
  directly from `index.html`. Studio copies these exact `.css`, `.js`, and
  `.mjs` source files into the browser artifact.
- Keep each direct source as a leaf file. Bundle or inline local CSS `url()` and
  `@import` dependencies and local JavaScript imports or re-exports. Explicit
  HTTPS, data, and fragment references remain available.
- Leave `<base href>` out of the entry document. HTTP and HTTPS dependency URLs
  need `//` and a host.
- Choose a provider that builds the JavaScript module graph for import maps,
  computed imports, and source-phase imports.
- Keep direct JavaScript within the pinned parser's accepted grammar. Inspection
  fails closed when it cannot establish the dependency boundary.
- End `break` and `continue` with `;` when another statement follows. The pinned
  grammar rejects a following regex statement when automatic semicolon
  insertion separates it from the restricted statement.
- The pinned grammar rejects import attributes on re-export statements. Import
  the remote module with its attributes, then use
  `export { value as default }` to preserve a default re-export. Enumerate named
  exports or choose a graph-building provider for a wildcard re-export.
- Keep projection hosts inside `#app-shell`.
- Inline project-owned images and fonts with the document. External HTTP URLs
  and `data:` URLs remain available.
- Use browser APIs for focused interaction. Choose the React or Svelte starter
  when the page needs component compilation, a local import graph, or separate
  browser assets.

Studio publishes the entry document and its declared local sources after
validating the HTML and projection hosts. Treat the built artifact as the
acceptance boundary for the page.

## Link custom results to notebook inputs

Keep projection hosts explicit in authored source. Custom regions need every
kernel input, a readable label, and a rendering-source reference such as
`{"path":"index.html"}`. Keep these attributes on authored elements outside
native output subtrees. Follow the installed Studio skill's
`references/projections.md` for the shared contract:

```python
import marimo_studio

print(marimo_studio.agent.skill().file("references/projections.md").read_text())
```

## Maintain project ignore rules

You own this view project's `.gitignore`. When adding libraries, extensions, or
build tools, ignore their generated files, caches, local configuration, and
secrets. Keep authored source, dependency manifests, and lockfiles tracked.
Studio keeps its own build state and lock files out of Git. Check
`git status --short --ignored` after running new tooling and update the view's
ignore rules before committing.
