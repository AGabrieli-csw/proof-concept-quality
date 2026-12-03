document.addEventListener("DOMContentLoaded", () => {
    const emptyState = document.getElementById("trendEmptyState");
    const chartWrapper = document.getElementById("trendChartWrapper");
    const canvas = document.getElementById("trendChart");
    const kbSelect = document.getElementById("trendKbSelect");
    const currentValue = document.getElementById("trendCurrentValue");
    const excludedRuns = document.getElementById("trendExcludedRuns");
    if (!emptyState || !chartWrapper || !canvas || !kbSelect || !window.Chart) return;

    let chart = null;
    let selectedKb = "";
    let latestData = null;

    const formatDate = (value) => {
        if (!value) return "";
        const iso = typeof value === "string" && /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/.test(value) ? `${value.replace(" ", "T")}Z` : value;
        const date = new Date(iso);
        if (Number.isNaN(date.getTime())) return String(value);
        return new Intl.DateTimeFormat("it-IT", {
            day: "2-digit",
            month: "2-digit",
            year: "2-digit",
            hour: "2-digit",
            minute: "2-digit",
        }).format(date);
    };

    const renderChart = (runs) => {
        const points = runs.filter((run) => run.kb_name === selectedKb);
        if (!points.length) {
            chartWrapper.hidden = true;
            emptyState.hidden = false;
            if (currentValue) currentValue.textContent = "";
            return;
        }

        emptyState.hidden = true;
        chartWrapper.hidden = false;
        const latest = points[points.length - 1];
        if (currentValue) currentValue.textContent = `Ultimo CCR: ${latest.score.toFixed(1)}%`;

        const data = {
            labels: points.map((point) => `#${point.id} · ${formatDate(point.created_at)}`),
            datasets: [{
                    label: "CCR dei 3 indicatori",
                    data: points.map((point) => point.score),
                    borderColor: "#35776d",
                    backgroundColor: "rgba(53, 119, 109, 0.12)",
                    pointBackgroundColor: "#b85f42",
                    pointBorderColor: "#ffffff",
                    pointBorderWidth: 2,
                    pointRadius: 5,
                    pointHoverRadius: 7,
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.25
                }, {
                    label: "Copertura",
                    data: points.map((point) => point.metrics.coverage),
                    borderColor: "#2563eb",
                    backgroundColor: "transparent",
                    borderWidth: 1.5,
                    borderDash: [5,4],
                    pointRadius: 3,
                    pointHoverRadius: 5,
                    fill: false,
                    tension: 0.25
                }, {
                    label: "Qualità ridondanza (1 - R)",
                    data: points.map((point) => point.metrics.redundancyQuality),
                    borderColor: "#d97706",
                    backgroundColor: "transparent",
                    borderWidth: 1.5,
                    borderDash: [5,4],
                    pointRadius: 3,
                    pointHoverRadius: 5,
                    fill: false,
                    tension: 0.25
                }, {
                    label: "Coerenza",
                    data: points.map((point) => point.metrics.coherence),
                    borderColor: "#7c3aed",
                    backgroundColor: "transparent",
                    borderWidth: 1.5,
                    borderDash: [5,4],
                    pointRadius: 3,
                    pointHoverRadius: 5,
                    fill: false,
                    tension: 0.25
                }
            ]
        };

        const options = {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { 
                mode: "index", 
                intersect: false 
            },
            plugins: {
                legend: {
                    display: true,
                    position: "top",
                    labels: { 
                        usePointStyle: true, 
                        boxWidth: 8, 
                        padding: 14 
                    }
                },
                tooltip: {
                    callbacks: {
                        label: (context) => `${context.dataset.label}: ${context.parsed.y.toFixed(1)}%`,
                    }
                }
            },
            scales: {
                y: {
                    min: 0,
                    max: 100,
                    ticks: {
                        callback: (value) => `${value}%` 
                    },
                    grid: { 
                        color: "rgba(100, 116, 139, 0.12)" 
                    }
                },
                x: { 
                    grid: { 
                        display: false 
                    } 
                }
            }
        };

        if (chart) {
            chart.data = data;
            chart.options = options;
            chart.update();
        } else {
            chart = new Chart(canvas, { 
                type: "line", 
                data, 
                options 
            });
        }
    };

    const applyTrendData = (data) => {
        if (!data) return;
        const excludedCount = (data.excluded_by_kb && data.excluded_by_kb[selectedKb]) || 0;
        if (excludedRuns) {
            excludedRuns.textContent = excludedCount ? `${excludedCount} ${excludedCount === 1 ? "esecuzione completata" : "esecuzioni completate"} di questa KB esclusa perché manca almeno uno dei tre valori.` : "";
        }
        renderChart(data.runs || []);
    };

    const loadTrend = async () => {
        // Evita polling mentre la scheda è in background
        if (document.hidden) return; 

        try {
            const response = await fetch("/api/quality-trend", { 
                cache: "no-store" 
            });
            if (!response.ok) throw new Error("Impossibile caricare lo storico.");
            const data = await response.json();
            latestData = data;

            const previousSelection = selectedKb;
            kbSelect.replaceChildren(...data.kb_names.map((name) => new Option(name, name)));
            selectedKb = data.kb_names.includes(previousSelection) ? previousSelection : data.default_kb || "";
            kbSelect.value = selectedKb;
            applyTrendData(data);
        } catch (error) {
            if (chart) chart.destroy();
            chart = null;
            chartWrapper.hidden = true;
            emptyState.hidden = false;
            const title = emptyState.querySelector(".empty-title");
            const text = emptyState.querySelector(".empty-text");
            if (title) title.textContent = "Storico non disponibile";
            if (text) text.textContent = error.message;
        }
    };

    kbSelect.addEventListener("change", () => {
        selectedKb = kbSelect.value;
        applyTrendData(latestData);
    });

    loadTrend();
    window.setInterval(loadTrend, 15000);
});

