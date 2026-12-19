#!/usr/bin/env python3
"""Build classical scholarly monograph static website from AnnotatedTransformer.ipynb.

Features:
- Converts an executed Jupyter Notebook into a classical Tufte / bookish HTML
  monograph (#fffff8 ivory paper, self-hosted ET Book + Noto Serif SC Songti +
  LXGW WenKai Kaiti annotations, Harvard Crimson accents).
- Coalesces consecutive `stream` / `text/plain` outputs within each code cell
  into a single unified light-paper output block.
- Syncs `web_template/fonts/` -> `<output_dir>/fonts/` and `images/` ->
  `<output_dir>/images/` while preserving `CNAME`.
- Dual image path support:
  - HTML output (`docs/index.html`) uses local relative `images/...` paths.
  - Notebook post-processing rewrites Markdown/HTML image paths in
    `AnnotatedTransformer.ipynb` to `https://raw.githubusercontent.com/...`
    so opening the notebook directly in Google Colab displays all diagrams.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag
import mistune
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, get_lexer_by_name
from pygments.util import ClassNotFound

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = Path(__file__).resolve().parent

GITHUB_REPO_SLUG = "VitalyAnkh/annotated-transformer-zh"
GITHUB_BRANCH = "main"
GITHUB_URL = f"https://github.com/{GITHUB_REPO_SLUG}"
COLAB_URL = (
    f"https://colab.research.google.com/github/{GITHUB_REPO_SLUG}"
    f"/blob/{GITHUB_BRANCH}/AnnotatedTransformer.ipynb"
)
RAW_IMAGES_BASE = (
    f"https://raw.githubusercontent.com/{GITHUB_REPO_SLUG}"
    f"/{GITHUB_BRANCH}/images/"
)
CNAME_DOMAIN = "transformer.vitalyr.com"

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
VEGALITE_MIME_RE = re.compile(
    r"^application/vnd\.vega(?:lite)?\.v\d+\+json$"
)


def rewrite_md_images_for_colab(md_text: str) -> str:
    """Rewrite relative `images/...` references in Markdown/HTML for Colab."""
    md_text = re.sub(
        r"(!\[[^\]]*\]\()(?:\./)?images/([^)\s]+)",
        lambda m: f"{m.group(1)}{RAW_IMAGES_BASE}{m.group(2)}",
        md_text,
    )
    md_text = re.sub(
        r'(<img\b[^>]*?\bsrc=["\'])(?:\./)?images/([^"\']+["\'])',
        lambda m: f"{m.group(1)}{RAW_IMAGES_BASE}{m.group(2)}",
        md_text,
    )
    return md_text


def rewrite_md_images_for_web(md_text: str) -> str:
    """Normalize raw GitHub or `./images/...` paths to local `images/...`."""
    raw_prefix_re = re.escape(RAW_IMAGES_BASE)
    md_text = re.sub(
        rf"(!\[[^\]]*\]\()(?:{raw_prefix_re}|(?:\./)?images/)([^)\s]+)",
        r"\1images/\2",
        md_text,
    )
    md_text = re.sub(
        rf'(<img\b[^>]*?\bsrc=["\'])(?:{raw_prefix_re}|(?:\./)?images/)([^"\']+["\'])',
        r"\1images/\2",
        md_text,
    )
    return md_text


def patch_notebook_for_colab(nb_path: Path) -> int:
    """Rewrite Markdown image URLs in notebook in-place for Google Colab."""
    with nb_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    updated_cells = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", [])
        was_list = isinstance(source, list)
        raw_text = "".join(source) if was_list else str(source)
        patched_text = rewrite_md_images_for_colab(raw_text)
        if patched_text != raw_text:
            cell["source"] = (
                patched_text.splitlines(keepends=True)
                if was_list
                else patched_text
            )
            updated_cells += 1

    if updated_cells > 0:
        with nb_path.open("w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
            f.write("\n")

    return updated_cells


def gfm_slugify(text: str, seen: dict[str, int]) -> str:
    """Generate GitHub-Flavored Markdown compatible heading IDs (CJK-safe)."""
    slug = text.strip().lower()
    slug = re.sub(r"[\r\n]+", " ", slug)
    slug = re.sub(r"[^\w\s-]", "", slug, flags=re.UNICODE)
    slug = slug.replace(" ", "-")
    if not slug:
        slug = "section"
    if slug in seen:
        seen[slug] += 1
        return f"{slug}-{seen[slug]}"
    seen[slug] = 0
    return slug


def clean_stream_text(text: str) -> str:
    """Strip ANSI escape codes and collapse carriage-return progress lines."""
    text = ANSI_ESCAPE_RE.sub("", text)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if "\r" in line:
            parts = [p for p in line.split("\r") if p != ""]
            line = parts[-1] if parts else ""
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def highlight_code_block(code: str, lang: str = "python") -> str:
    """Syntax-highlight code with Pygments, falling back to escaped HTML."""
    try:
        lexer = (
            PythonLexer()
            if lang in ("python", "py", "")
            else get_lexer_by_name(lang)
        )
    except ClassNotFound:
        return html.escape(code)
    formatter = HtmlFormatter(nowrap=True)
    return highlight(code, lexer, formatter).rstrip("\n")


def create_markdown_renderer() -> Any:
    """Create Mistune Markdown parser with table & strikethrough plugins."""
    return mistune.create_markdown(
        escape=False,
        plugins=["strikethrough", "table"],
    )


def render_markdown_with_math(md_text: str, md_parser: Any) -> str:
    """Render Markdown while protecting `$...$` and `$$...$$` from mangling."""
    code_store: list[str] = []
    math_blocks: list[str] = []
    math_inlines: list[str] = []

    def stash_code(match: re.Match[str]) -> str:
        idx = len(code_store)
        code_store.append(match.group(0))
        return f"ZXCODETOKEN{idx}XZ"

    # 1. Protect fenced code blocks and inline backtick spans first
    protected = re.sub(
        r"(^|\n)([ \t]*`{3,}[\s\S]*?\n[ \t]*`{3,}|[ \t]*~{3,}[\s\S]*?\n[ \t]*~{3,})",
        lambda m: f"{m.group(1)}{stash_code(m)}",
        md_text,
    )
    protected = re.sub(r"(`+)([^`]|(?!\1)`)+?\1", stash_code, protected)

    # 2. Protect display math: $$...$$ and \[...\]
    def stash_display_math(match: re.Match[str]) -> str:
        raw_inner = match.group(1)
        line_start = protected.rfind("\n", 0, match.start()) + 1
        line_end = match.start()
        line_prefix = protected[line_start:line_end]
        bq_match = re.match(r"^(\s*(?:>\s*)+)", line_prefix)
        if bq_match:
            raw_inner = re.sub(r"(?m)^\s*(?:>\s*)+", "", raw_inner)
            bq_prefix = bq_match.group(1)
            idx = len(math_blocks)
            math_blocks.append(raw_inner.strip())
            return f"\n{bq_prefix}\n{bq_prefix}ZXMATHBLOCK{idx}XZ\n{bq_prefix}\n"
        idx = len(math_blocks)
        math_blocks.append(raw_inner.strip())
        return f"\n\nZXMATHBLOCK{idx}XZ\n\n"

    protected = re.sub(r"\$\$([\s\S]+?)\$\$", stash_display_math, protected)
    protected = re.sub(r"\\\[([\s\S]+?)\\\]", stash_display_math, protected)

    # 3. Protect inline math: $...$ (allowing single line-wrap within paragraph) and \(...\)
    def stash_inline_math(match: re.Match[str]) -> str:
        raw_inner = match.group(1)
        line_start = protected.rfind("\n", 0, match.start()) + 1
        line_end = match.start()
        line_prefix = protected[line_start:line_end]
        if re.match(r"^\s*>", line_prefix):
            raw_inner = re.sub(r"\n\s*(?:>\s*)+", " ", raw_inner)
        else:
            raw_inner = re.sub(r"\s*\n\s*", " ", raw_inner)
        idx = len(math_inlines)
        math_inlines.append(raw_inner.strip())
        return f"ZXMATHINLINE{idx}XZ"

    protected = re.sub(
        r"(?<!\\)\$((?:\\.|[^$\n]|\n(?!\s*\n))+?)(?<!\\)\$",
        stash_inline_math,
        protected,
    )
    protected = re.sub(r"\\\(([\s\S]+?)\\\)", stash_inline_math, protected)

    # 4. Restore code blocks & inline code before Markdown parsing
    for idx, original_code in enumerate(code_store):
        cleaned_code = original_code.lstrip("\n")
        protected = protected.replace(f"ZXCODETOKEN{idx}XZ", cleaned_code)

    # 5. Parse Markdown -> HTML
    rendered_html = md_parser(protected)

    # 5b. Fix CommonMark CJK flanking-delimiter edge case (e.g. `**术语（Term）**结构`)
    # while leaving `<pre>...</pre>` and `<code>...</code>` untouched.
    html_code_store: list[str] = []

    def stash_html_code(match: re.Match[str]) -> str:
        idx = len(html_code_store)
        html_code_store.append(match.group(0))
        return f"ZXHTMLCODE{idx}XZ"

    rendered_html = re.sub(
        r"<pre[\s\S]*?</pre>|<code[\s\S]*?</code>",
        stash_html_code,
        rendered_html,
    )
    rendered_html = re.sub(
        r"\*\*(?!\s)([^\n*]+?)(?<!\s)\*\*",
        r"<strong>\1</strong>",
        rendered_html,
    )
    for idx, snippet in enumerate(html_code_store):
        rendered_html = rendered_html.replace(f"ZXHTMLCODE{idx}XZ", snippet)

    # 6. Highlight fenced code blocks inside Markdown if any
    def highlight_md_pre(match: re.Match[str]) -> str:
        lang = match.group(1) or ""
        raw_code = html.unescape(match.group(2))
        highlighted = highlight_code_block(raw_code, lang)
        return f'<pre class="code-pre highlight"><code>{highlighted}</code></pre>'

    rendered_html = re.sub(
        r'<pre><code(?:\s+class="language-([^"]+)")?>([\s\S]*?)</code></pre>',
        highlight_md_pre,
        rendered_html,
    )

    # 7. Restore display and inline math placeholders safely escaped
    for idx, tex in enumerate(math_blocks):
        token = f"ZXMATHBLOCK{idx}XZ"
        replacement = f'<div class="math-display">{html.escape(tex)}</div>'
        rendered_html = re.sub(
            rf"<p>\s*{token}\s*</p>",
            lambda _m, r=replacement: r,
            rendered_html,
        )
        rendered_html = rendered_html.replace(token, replacement)

    for idx, tex in enumerate(math_inlines):
        token = f"ZXMATHINLINE{idx}XZ"
        replacement = f'<span class="math-inline">{html.escape(tex)}</span>'
        rendered_html = rendered_html.replace(token, replacement)

    return rendered_html


def strip_hero_header_from_first_cell(md_text: str) -> tuple[str | None, str]:
    """Extract H1 title from first cell and remove duplicate title/paper link."""
    extracted_title: str | None = None

    h1_html = re.search(
        r"<center>\s*<h1[^>]*>([\s\S]*?)</h1>\s*</center>",
        md_text,
        flags=re.IGNORECASE,
    )
    if h1_html:
        extracted_title = re.sub(r"\s+", " ", h1_html.group(1)).strip()
        start_i, end_i = h1_html.start(), h1_html.end()
        md_text = md_text[:start_i] + md_text[end_i:]
    else:
        h1_md = re.search(r"(?m)^#\s+(.+)$", md_text)
        if h1_md:
            extracted_title = h1_md.group(1).strip()
            start_i, end_i = h1_md.start(), h1_md.end()
            md_text = md_text[:start_i] + md_text[end_i:]

    md_text = re.sub(
        r"<center>\s*<p>\s*<a[^>]*1706\.03762[^>]*>[\s\S]*?</a>\s*</p>\s*</center>",
        "",
        md_text,
        count=1,
        flags=re.IGNORECASE,
    )
    return extracted_title, md_text.strip()


def extract_vegalite_spec_from_html(raw_html: str) -> dict[str, Any] | None:
    """Extract Vega-Lite JSON specification from Altair's HTML renderer output."""
    if "altair-viz-" not in raw_html and "vegaEmbed" not in raw_html:
        return None

    decoder = json.JSONDecoder()
    marker_match = re.search(r"\}\)\s*\(\s*\{", raw_html)
    if marker_match:
        brace_idx = raw_html.find("{", marker_match.start() + 2)
        if brace_idx != -1:
            try:
                spec, _ = decoder.raw_decode(raw_html, brace_idx)
                if isinstance(spec, dict) and (
                    "$schema" in spec
                    or "mark" in spec
                    or "hconcat" in spec
                    or "layer" in spec
                ):
                    return spec
            except json.JSONDecodeError:
                pass

    embed_match = re.search(r"vegaEmbed\s*\([^,]+,\s*\{", raw_html)
    if embed_match:
        brace_idx = raw_html.rfind("{", embed_match.start(), embed_match.end())
        if brace_idx != -1:
            try:
                spec, _ = decoder.raw_decode(raw_html, brace_idx)
                if isinstance(spec, dict):
                    return spec
            except json.JSONDecodeError:
                pass

    return None


def extract_vegalite_spec(data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract Vega-Lite spec from either vnd.vegalite.*+json or Altair HTML."""
    for mime_key, val in data.items():
        if VEGALITE_MIME_RE.match(mime_key):
            if isinstance(val, dict):
                return val
            raw_str = "".join(val) if isinstance(val, list) else str(val)
            try:
                parsed = json.loads(raw_str)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

    if "text/html" in data:
        raw_html = (
            "".join(data["text/html"])
            if isinstance(data["text/html"], list)
            else str(data["text/html"])
        )
        return extract_vegalite_spec_from_html(raw_html)

    return None


def postprocess_markdown_cell_html(
    cell_html: str,
    slug_seen: dict[str, int],
    toc_entries: list[dict[str, Any]],
) -> str:
    """Enhance headings, classical excursus sections, blockquotes, figures, and tables."""
    soup = BeautifulSoup(cell_html, "html.parser")

    # 1. Detect inline TOC cell (<h3>目录</h3> or <h3> Table of Contents </h3> + <ul>)
    first_h3 = soup.find("h3")
    if first_h3 and soup.find("ul"):
        h3_text = first_h3.get_text(" ", strip=True).lower()
        if "目录" in h3_text or "table of contents" in h3_text:
            return (
                '<details class="inline-toc-card">'
                "<summary><span>展开文章章节目录</span></summary>"
                f'<div class="inline-toc-body">{cell_html}</div>'
                "</details>"
            )

    # 2. Wrap tables for responsive horizontal scrolling
    for table in soup.find_all("table"):
        if not (
            isinstance(table.parent, Tag)
            and "table-wrapper" in (table.parent.get("class") or [])
        ):
            wrapper = soup.new_tag("div", attrs={"class": "table-wrapper"})
            table.wrap(wrapper)

    # 3. Classify blockquotes (Harvard NLP Kaiti commentary vs deep-dive)
    for bq in soup.find_all("blockquote"):
        bq_text = bq.get_text(" ", strip=True)
        existing_classes = list(bq.get("class") or [])
        if bq_text.startswith("深入解析"):
            existing_classes.append("blockquote-deep-dive")
        else:
            existing_classes.append("blockquote-annotation")
        bq["class"] = existing_classes

    # 4. Upgrade standalone images into <figure class="article-figure"> with Kaiti captions
    for img in list(soup.find_all("img")):
        img["loading"] = "lazy"
        alt_text = (img.get("alt") or "").strip()
        parent = img.parent
        if isinstance(parent, Tag) and parent.name in ("p", "center"):
            meaningful_siblings = [
                ch
                for ch in parent.contents
                if ch is not img
                and not (isinstance(ch, NavigableString) and not ch.strip())
            ]
            if not meaningful_siblings:
                fig = soup.new_tag("figure", attrs={"class": "article-figure"})
                parent.replace_with(fig)
                fig.append(img)
                if alt_text and alt_text.lower() not in ("image", "img"):
                    cap = soup.new_tag("figcaption")
                    cap.string = alt_text
                    fig.append(cap)

    # 5. Assign GFM heading IDs, record TOC entries, and add hover anchor links
    for heading in soup.find_all(["h1", "h2", "h3", "h4"]):
        level = int(heading.name[1])
        plain_title = heading.get_text("", strip=True)
        if not plain_title:
            continue

        heading_id = heading.get("id") or gfm_slugify(plain_title, slug_seen)
        heading["id"] = heading_id

        is_deep_dive = plain_title.startswith("深入解析")
        display_label = plain_title
        if is_deep_dive:
            display_label = (
                re.sub(r"^深入解析[：:\s]*", "", plain_title).strip()
                or plain_title
            )

        toc_entries.append(
            {
                "level": level,
                "id": heading_id,
                "title": display_label,
                "is_deep_dive": is_deep_dive,
            }
        )

        anchor = soup.new_tag(
            "a",
            attrs={
                "class": "heading-anchor",
                "href": f"#{heading_id}",
                "aria-label": f"定位到 {plain_title}",
            },
        )
        anchor.string = "#"
        heading.append(anchor)

    # 6. Wrap `<h4>深入解析：...</h4>` and its following siblings in a classical Excursus block
    top_children = list(soup.contents)
    idx = 0
    while idx < len(top_children):
        node = top_children[idx]
        if (
            isinstance(node, Tag)
            and node.name == "h4"
            and node.get_text("", strip=True).startswith("深入解析")
        ):
            sec_mark = soup.new_tag(
                "span",
                attrs={"class": "excursus-mark", "aria-hidden": "true"},
            )
            sec_mark.string = "§"
            node.insert(0, sec_mark)

            card = soup.new_tag("section", attrs={"class": "deep-dive-card"})
            node.insert_before(card)
            card.append(node.extract())

            j = idx + 1
            while j < len(top_children):
                nxt = top_children[j]
                if isinstance(nxt, Tag) and nxt.name in (
                    "h1",
                    "h2",
                    "h3",
                    "h4",
                ):
                    break
                card.append(nxt.extract())
                j += 1
            idx = j
        else:
            idx += 1

    return str(soup)


def render_cell_outputs(
    outputs: list[dict[str, Any]],
    chart_counter: list[int],
    md_parser: Any,
) -> str:
    """Render code cell outputs, coalescing consecutive stream / plain-text outputs."""
    rendered_parts: list[str] = []
    pending_text_chunks: list[str] = []
    pending_stderr_chunks: list[str] = []

    def flush_pending_text() -> None:
        if not pending_text_chunks:
            return
        merged = "".join(pending_text_chunks)
        pending_text_chunks.clear()
        cleaned = clean_stream_text(merged).strip("\n")
        if not cleaned.strip():
            return
        rendered_parts.append(
            '<div class="output-text-block">'
            '<div class="output-label">运行结果</div>'
            f'<pre class="cell-output-stdout"><code>{html.escape(cleaned)}</code></pre>'
            "</div>"
        )

    def flush_pending_stderr() -> None:
        if not pending_stderr_chunks:
            return
        merged = "".join(pending_stderr_chunks)
        pending_stderr_chunks.clear()
        cleaned = clean_stream_text(merged).strip("\n")
        if not cleaned.strip():
            return
        rendered_parts.append(
            '<div class="output-text-block">'
            '<div class="output-label">提示信息</div>'
            f'<pre class="cell-output-stderr"><code>{html.escape(cleaned)}</code></pre>'
            "</div>"
        )

    def flush_all_pending() -> None:
        flush_pending_text()
        flush_pending_stderr()

    for out in outputs:
        out_type = out.get("output_type", "")

        if out_type == "stream":
            stream_name = out.get("name", "stdout")
            raw_text = (
                "".join(out.get("text", []))
                if isinstance(out.get("text"), list)
                else str(out.get("text", ""))
            )
            if stream_name == "stderr":
                flush_pending_text()
                pending_stderr_chunks.append(raw_text)
            else:
                flush_pending_stderr()
                pending_text_chunks.append(raw_text)

        elif out_type in ("execute_result", "display_data"):
            data = out.get("data", {})
            if not isinstance(data, dict):
                continue

            # Priority 1: Interactive Vega-Lite / Altair chart
            vl_spec = extract_vegalite_spec(data)
            if vl_spec is not None:
                flush_all_pending()
                chart_idx = chart_counter[0]
                chart_counter[0] += 1
                spec_id = f"vl-spec-{chart_idx}"
                safe_json = json.dumps(
                    vl_spec, ensure_ascii=False, separators=(",", ":")
                ).replace("</", "<\\/")
                rendered_parts.append(
                    '<div class="output-chart-card">'
                    f'<div class="vegalite-chart" id="vl-chart-{chart_idx}" '
                    f'data-spec-id="{spec_id}"></div>'
                    f'<script type="application/json" id="{spec_id}">'
                    f"{safe_json}</script>"
                    "</div>"
                )
                continue

            # Priority 2: Rich HTML output (e.g., Pandas DataFrame)
            if "text/html" in data:
                raw_html = (
                    "".join(data["text/html"])
                    if isinstance(data["text/html"], list)
                    else str(data["text/html"])
                )
                if raw_html.strip():
                    flush_all_pending()
                    rendered_parts.append(
                        f'<div class="cell-output-html">{raw_html}</div>'
                    )
                    continue

            # Priority 3: SVG / PNG / JPEG image output
            if "image/svg+xml" in data:
                flush_all_pending()
                svg = (
                    "".join(data["image/svg+xml"])
                    if isinstance(data["image/svg+xml"], list)
                    else str(data["image/svg+xml"])
                )
                rendered_parts.append(
                    f'<div class="cell-output-image">{svg}</div>'
                )
                continue

            if "image/png" in data:
                flush_all_pending()
                b64 = (
                    "".join(data["image/png"])
                    if isinstance(data["image/png"], list)
                    else str(data["image/png"])
                ).strip()
                rendered_parts.append(
                    '<div class="cell-output-image">'
                    f'<img src="data:image/png;base64,{b64}" alt="图表输出" loading="lazy" />'
                    "</div>"
                )
                continue

            if "image/jpeg" in data:
                flush_all_pending()
                b64 = (
                    "".join(data["image/jpeg"])
                    if isinstance(data["image/jpeg"], list)
                    else str(data["image/jpeg"])
                ).strip()
                rendered_parts.append(
                    '<div class="cell-output-image">'
                    f'<img src="data:image/jpeg;base64,{b64}" alt="图表输出" loading="lazy" />'
                    "</div>"
                )
                continue

            # Priority 4: Markdown output
            if "text/markdown" in data:
                flush_all_pending()
                md_out = (
                    "".join(data["text/markdown"])
                    if isinstance(data["text/markdown"], list)
                    else str(data["text/markdown"])
                )
                rendered_md = render_markdown_with_math(md_out, md_parser)
                rendered_parts.append(
                    f'<div class="cell-output-html">{rendered_md}</div>'
                )
                continue

            # Priority 5: Plain text execute_result (coalesced into unified output block)
            if "text/plain" in data:
                plain = (
                    "".join(data["text/plain"])
                    if isinstance(data["text/plain"], list)
                    else str(data["text/plain"])
                )
                if plain.strip():
                    flush_pending_stderr()
                    if pending_text_chunks and not pending_text_chunks[
                        -1
                    ].endswith("\n"):
                        pending_text_chunks.append("\n")
                    pending_text_chunks.append(
                        plain if plain.endswith("\n") else f"{plain}\n"
                    )

        elif out_type == "error":
            flush_all_pending()
            tb = "\n".join(out.get("traceback", []))
            if not tb:
                tb = f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
            tb_clean = clean_stream_text(tb).strip("\n")
            rendered_parts.append(
                '<div class="output-text-block">'
                '<div class="output-label">错误输出</div>'
                f'<pre class="cell-output-error"><code>{html.escape(tb_clean)}</code></pre>'
                "</div>"
            )

    flush_all_pending()

    if not rendered_parts:
        return ""
    return '<div class="cell-outputs">' + "\n".join(rendered_parts) + "</div>"


def build_toc_html(toc_entries: list[dict[str, Any]]) -> str:
    """Build sidebar Table of Contents list HTML with crimson § section marks."""
    if not toc_entries:
        return (
            '<p style="padding:0.5rem 0.65rem;color:#706b61;font-size:0.85rem;">'
            "暂无目录</p>"
        )

    items: list[str] = ['<ul class="toc-list">']
    for entry in toc_entries:
        lvl = min(max(int(entry["level"]), 1), 4)
        hid = html.escape(entry["id"], quote=True)
        title = html.escape(entry["title"])
        sec_mark = (
            '<span class="toc-sec-mark" aria-hidden="true">§</span>'
            if entry.get("is_deep_dive")
            else ""
        )
        items.append(
            f'<li class="toc-item toc-level-{lvl}">'
            f'<a class="toc-link" href="#{hid}">{sec_mark}<span>{title}</span></a>'
            "</li>"
        )
    items.append("</ul>")
    return "\n".join(items)


def sync_assets_preserving_cname(
    images_src: Path,
    fonts_src: Path,
    output_dir: Path,
    sync_images: bool = True,
) -> None:
    """Sync `fonts/` and `images/` into `<output_dir>/` without disturbing `CNAME`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cname_path = output_dir / "CNAME"
    existing_cname: str | None = None
    if cname_path.exists():
        existing_cname = cname_path.read_text(encoding="utf-8")

    if fonts_src.is_dir():
        shutil.copytree(fonts_src, output_dir / "fonts", dirs_exist_ok=True)

    if sync_images and images_src.is_dir():
        shutil.copytree(images_src, output_dir / "images", dirs_exist_ok=True)

    if existing_cname is not None:
        cname_path.write_text(existing_cname, encoding="utf-8")
    elif output_dir.resolve() == (REPO_ROOT / "docs").resolve():
        cname_path.write_text(f"{CNAME_DOMAIN}\n", encoding="utf-8")


def build_site(
    nb_path: Path,
    output_html_path: Path,
    images_dir: Path,
    sync_images: bool = True,
    patch_colab_nb: bool = True,
) -> dict[str, int]:
    """Convert executed Jupyter Notebook into classical scholarly HTML page."""
    with nb_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    md_parser = create_markdown_renderer()
    slug_seen: dict[str, int] = {}
    toc_entries: list[dict[str, Any]] = []
    chart_counter = [0]
    rendered_cells: list[str] = []

    hero_title = "The Annotated Transformer：逐行实现与深度解析"
    first_md_seen = False
    md_count = 0
    code_count = 0

    for cell in nb.get("cells", []):
        ctype = cell.get("cell_type")
        raw_src = (
            "".join(cell.get("source", []))
            if isinstance(cell.get("source"), list)
            else str(cell.get("source", ""))
        )

        if ctype == "markdown":
            if not raw_src.strip():
                continue
            md_count += 1
            web_md = rewrite_md_images_for_web(raw_src)
            if not first_md_seen:
                first_md_seen = True
                extracted, web_md = strip_hero_header_from_first_cell(web_md)
                if extracted:
                    hero_title = extracted
                if not web_md.strip():
                    continue

            cell_html = render_markdown_with_math(web_md, md_parser)
            enhanced_html = postprocess_markdown_cell_html(
                cell_html, slug_seen, toc_entries
            )
            rendered_cells.append(f'<div class="md-cell">{enhanced_html}</div>')

        elif ctype == "code":
            outputs = cell.get("outputs", []) or []
            if not raw_src.strip() and not outputs:
                continue
            code_count += 1
            highlighted = highlight_code_block(raw_src, "python")
            outputs_html = render_cell_outputs(outputs, chart_counter, md_parser)
            rendered_cells.append(
                '<div class="code-cell-group">'
                '<button type="button" class="copy-code-btn" data-label="复制">复制</button>'
                f'<pre class="code-pre highlight"><code>{highlighted}</code></pre>'
                f"{outputs_html}"
                "</div>"
            )

    style_css = (TEMPLATE_DIR / "style.css").read_text(encoding="utf-8")
    template_html = (TEMPLATE_DIR / "template.html").read_text(encoding="utf-8")

    toc_html = build_toc_html(toc_entries)
    notebook_html = "\n\n".join(rendered_cells)
    page_title = (
        hero_title
        if "Annotated Transformer" in hero_title
        else f"{hero_title} · The Annotated Transformer 中文融合版"
    )

    final_html = (
        template_html.replace("{{PAGE_TITLE}}", html.escape(page_title))
        .replace("{{HERO_TITLE}}", html.escape(hero_title))
        .replace("{{STYLE_CSS}}", style_css)
        .replace("{{GITHUB_URL}}", GITHUB_URL)
        .replace("{{COLAB_URL}}", COLAB_URL)
        .replace("{{TOC_HTML}}", toc_html)
        .replace("{{NOTEBOOK_HTML}}", notebook_html)
    )

    output_dir = output_html_path.parent
    sync_assets_preserving_cname(
        images_src=images_dir,
        fonts_src=TEMPLATE_DIR / "fonts",
        output_dir=output_dir,
        sync_images=sync_images,
    )

    output_html_path.write_text(final_html, encoding="utf-8")

    patched_cells = 0
    if patch_colab_nb:
        patched_cells = patch_notebook_for_colab(nb_path)

    return {
        "markdown_cells": md_count,
        "code_cells": code_count,
        "toc_entries": len(toc_entries),
        "charts": chart_counter[0],
        "colab_patched_cells": patched_cells,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build classical monograph site from AnnotatedTransformer.ipynb"
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=REPO_ROOT / "AnnotatedTransformer.ipynb",
        help="Path to input Jupyter Notebook (.ipynb)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "docs" / "index.html",
        help="Path to output HTML file (default: docs/index.html)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=REPO_ROOT / "images",
        help="Source images directory to sync into <output_dir>/images/",
    )
    parser.add_argument(
        "--no-sync-images",
        action="store_true",
        help="Do not copy images/ into output directory",
    )
    parser.add_argument(
        "--prepare-colab-nb",
        action="store_true",
        help="Ensure Markdown image paths in --notebook use raw.githubusercontent.com URLs",
    )
    parser.add_argument(
        "--only-prepare-colab-nb",
        action="store_true",
        help="Only rewrite Markdown image paths in --notebook for Colab and exit",
    )
    parser.add_argument(
        "--no-patch-colab-nb",
        action="store_true",
        help="Do not modify --notebook in place when building HTML",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nb_path = args.notebook.resolve()
    if not nb_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    if args.only_prepare_colab_nb:
        patched = patch_notebook_for_colab(nb_path)
        print(
            f"[build_site] Patched {patched} Markdown cell(s) in "
            f"{nb_path.name} for Google Colab."
        )
        return

    patch_colab = args.prepare_colab_nb or (not args.no_patch_colab_nb)
    stats = build_site(
        nb_path=nb_path,
        output_html_path=args.output.resolve(),
        images_dir=args.images_dir.resolve(),
        sync_images=not args.no_sync_images,
        patch_colab_nb=patch_colab,
    )
    print(
        f"[build_site] Built {args.output} "
        f"(md={stats['markdown_cells']}, code={stats['code_cells']}, "
        f"toc={stats['toc_entries']}, charts={stats['charts']}, "
        f"colab_patched_cells={stats['colab_patched_cells']})"
    )


if __name__ == "__main__":
    main()
