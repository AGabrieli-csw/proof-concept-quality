/*
    JS per la ricerca dinamica tra i chunk.
*/

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById('globalSearchForm');
    const input = document.getElementById('globalSearchInput');
    const results = document.getElementById('globalSearchResults');
    const container = document.getElementById('globalSearch');
    if (!form || !input || !results || !container) return;

    let debounceTimer = null;
    let requestId = 0;
    let activeController = null;

    const showMessage = (message) => {
        results.replaceChildren();
        const element = document.createElement("p");
        element.className = "search-empty";
        element.textContent = message;
        results.appendChild(element);
        results.hidden = false;
    };

    const addText = (parent, tag, className, text) => {
        const element = document.createElement(tag);
        if (className) element.className = className;
        element.textContent = text;
        parent.appendChild(element);
        return element;  
    };

    const renderHighlightedExcerpt = (parent, excerpt, query) => {
        const p = document.createElement('p');
        p.className = 'search-result-excerpt';
        const terms = [...new Set(query.toLowerCase().match(/\w+/g) || [])].filter((t) => t.length >= 2);
        if (!terms.length) {
            p.textContent = excerpt;
            parent.appendChild(p);
            return;
        }
        const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
        const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
        excerpt.split(regex).forEach((part, idx) => {
            if (!part) return;
            if (idx % 2 === 1) {
                const mark = document.createElement('mark');
                mark.textContent = part;
                p.appendChild(mark);
            } else {
                p.appendChild(document.createTextNode(part));
            }
        });
        parent.appendChild(p);
    };

    const search = async () => {
        const query = input.value.trim();
        const currentRequest = ++requestId;
        if (activeController) activeController.abort();

        if (query.length < 2) {
            results.hidden = true;
            results.replaceChildren();
            return;
        }

        activeController = new AbortController();
        showMessage("Ricerca in corso...");
        try {
            const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`, {
                cache: "no-store",
                signal: activeController.signal
            });
            if (!response.ok) {
                throw new Error("Ricerca non disponibile.");
            }
            const data = await response.json();
            if (currentRequest !== requestId) return;

            results.replaceChildren();
            if (!data.results.length) {
                showMessage("Nessun risultato trovato.");
                return;
            }

            const count = data.results.length;
            const heading = `${count} ${count === 1 ? "risultato" : "risultati"} per "${data.query}"`;
            addText(results, "p", "search-results-heading", heading);

            data.results.forEach((result) => {
                const item = document.createElement("article");
                item.className = "search-result";

                const meta = document.createElement("div");
                meta.className = "search-result-meta";
                addText(meta, "strong", "", result.doc_id);
                const pageLabel = result.pages && result.pages.length ? `${result.pages.length > 1 ? "Pagine" : "Pagina"} ${result.pages.join(", ")}` : result.chunk_id;
                addText(meta, "span", "", pageLabel);
                item.appendChild(meta);

                const source = document.createElement("div");
                source.className = "search-result-source";
                addText(source, "span", "", result.chunk_id);
                addText(source, "span", "", `Chunking: ${(result.modes || []).join(", ")}`);
                item.appendChild(source);

                renderHighlightedExcerpt(item, result.excerpt || "", data.query);
                results.appendChild(item);
            });
            results.hidden = false;
        } catch (error) {
            if (error.name === "AbortError") return;
            if (currentRequest === requestId) showMessage(error.message || "Errore durante la ricerca.");
        }
    };

    form.addEventListener("submit", (event) => {
        event.preventDefault();
        clearTimeout(debounceTimer);
        search();
    });

    input.addEventListener("input", () => {
        clearTimeout(debounceTimer);
        requestId += 1;
        if (input.value.trim().length < 2) {
            if (activeController) activeController.abort();
            results.hidden = true;
            results.replaceChildren();
            return;
        }

        debounceTimer = setTimeout(search, 250);
    });

    input.addEventListener("focus", () => {
        if (input.value.trim().length >= 2 && results.children.length > 0) {
            results.hidden = false;
        }
    });

    input.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
            results.hidden = true;
            input.blur();
        }
    });

    document.addEventListener("click", (event) => {
        if (!container.contains(event.target)) results.hidden = true;
    });

});