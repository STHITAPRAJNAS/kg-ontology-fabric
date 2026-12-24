# Connect Confluence and SharePoint

For a folder of files, or a source of your own, see [this guide](./folder_and_custom_sources.md).

A source keeps one knowledge base equal to a set of Confluence spaces or SharePoint libraries: new, changed and removed pages, and who may read each page.

> **Tested against simulated servers only.** The requests follow the public API documents of December 2026. Run `check` on a small space first, and compare the readers it prints with what you see in Confluence or SharePoint.

## 1. Set the secrets

A source stores the *names* of environment variables, never the values. Names must start with `KG_FABRIC_CONN_`.

| Kind | Variables | The account needs |
|---|---|---|
| `confluence_cloud` | `base_url_env`, `user_env` (email), `token_env` | To see the spaces, their permissions, page restrictions and group members. For a service account token, leave out `user_env`; it is then sent as Bearer |
| `confluence_dc` | `base_url_env`, `token_env` (personal access token) | The same. The site must offer `/rest/api/space/{key}/permissions` |
| `sharepoint` | `azure_tenant_env`, `client_id_env`, `client_secret_env` | An Entra app that may read the site's files *and* their permissions. Microsoft names `Sites.FullControl.All` for complete permission data |

An account that cannot see a page does not index it. An account that cannot see *permissions* indexes the page for nobody.

## 2. Register, check, sync

Only a platform administrator can register, check or delete a source.

```bash
curl -X POST $URL/v1/sources -H 'Content-Type: application/json' -d '{
  "source_id": "payments-wiki", "tenant_id": "acme", "kind": "confluence_cloud",
  "kb_id": "kb_payments", "domain_tag": "payments", "spaces": ["PAY"],
  "base_url_env": "KG_FABRIC_CONN_WIKI_URL", "user_env": "KG_FABRIC_CONN_WIKI_USER", "token_env": "KG_FABRIC_CONN_WIKI_TOKEN"}'

curl -X POST "$URL/v1/sources/payments-wiki/check?tenant_id=acme"   # changes nothing; shows the readers of the first 20 pages
curl -X POST "$URL/v1/sources/payments-wiki/sync?tenant_id=acme"    # returns a job
```

`GET /v1/sources` and the **Sources** tab in `/ui` show the last result. Over MCP: `list_content_sources` and `sync_content_source`. The scheduled sync includes every source that is due (`sync_every_minutes`, 60 by default).

## 3. Match readers with your callers

A page is shown to a caller who holds one of its tokens, such as `group:<id>` or `user:<id>`.

- **From a JWT:** set `KG_FABRIC_JWT_PRINCIPAL_CLAIMS=group=groups,user=oid,user=email`. It turns those claims into tokens. Only name claims that your identity provider verifies and that users cannot edit.
- **When the ids differ:** Confluence has its own ids for groups. Use `"group_tokens": "name"` if your groups have the same names there, or `principal_map`: `{"group:1f3c...": ["group:<entra id>"]}`.
- **Everybody:** `principal_map: {"class:anonymous": ["public"]}` shows pages that are open to the internet to every caller. Without it, nobody sees them through that permission. If a principal contains all users of the site, also name it in `everyone`, such as `["class:all-licensed-users"]`.
- **SharePoint groups** ("Site Members"): Microsoft Graph does not list who is in them. Until you map them (`{"sitegroup:5": ["group:<entra id>"]}`), their members see nothing. The sync names every group that is missing.

## What the sync does

- **Space and page permissions together.** A reader must be able to open the space *and* pass every restriction on the page and on the pages and folders above it. Where a restriction names other groups than the space, their members are looked up, and the page gets the people who are in both. If a lookup fails, those people get no access.
- **Permissions are read again at every sync,** because a new restriction does not change the page's version. On a large site this is one or more requests per page. `permission_refresh_minutes` makes it rarer, and a page that was locked then stays visible for up to that long. A change *inside* a group arrives at once for pages that keep the group's token, and at the next refresh for pages that hold single people.
- **Old text is not shown to new readers.** When text and readers change together, the old text and its facts are removed first.
- **Too many removals are held.** If more than 30% of the pages (and more than five) disappear, none is removed and the report says so. If it is right, sync with `allow_large_delete=true` (administrators only). `max_delete_fraction` changes the limit.
- **A source that does not answer changes nothing.** The job is tried again.
- **Deleting a source deletes its pages,** because nobody would keep their permissions up to date.

## Not covered

- Confluence blog posts, comments, attachments, and whiteboards.
- SharePoint site pages (`.aspx`) and lists. Only files in libraries are read.
- PDF, PowerPoint and Excel files need `docling` installed. Without it they are listed under `skipped`. Word, Markdown, text, HTML and CSV work without it.
- SharePoint links "for people in the organization" do not make a file visible here, because only people who have the link can open it.
