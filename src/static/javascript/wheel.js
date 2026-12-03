/*
    JS per la ruota della fortuna.
*/

document.addEventListener("DOMContentLoaded", () => {
    const openBtn = document.getElementById('openWheelBtn');
    const closeBtn = document.getElementById('closeWheelBtn');
    const spinBtn = document.getElementById('spinWheelBtn');
    const dialog = document.getElementById('kbWheelDialog');
    const canvas = document.getElementById('kbWheelCanvas');
    const resultBox = document.getElementById('kbWheelResult');
    const resultTitle = document.getElementById('kbWheelResultTitle');
    const resultDesc = document.getElementById('kbWheelResultDesc');
    const resultAction = document.getElementById('kbWheelResultAction');  

    if (!openBtn || !dialog || !canvas || !spinBtn) return;

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    
    // Tic del piolo
    const playTick = () => {
        if (audioCtx.state === "suspended") audioCtx.resume();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(900, audioCtx.currentTime);
        osc.frequency.exponentialRampToValueAtTime(180, audioCtx.currentTime + 0.0350);

        gain.gain.setValueAtTime(0.18, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.035);

        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.04);
    };

    // Ding finale
    const playDing = () => {
        if (audioCtx.state === "suspended") audioCtx.resume();
        [523.25, 659.25, 783.99].forEach((freq, idx) => {
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(freq, audioCtx.currentTime + idx * 0.08);

            gain.gain.setValueAtTime(0.14, audioCtx.currentTime + idx * 0.08);
            gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + idx * 0.08 + 0.45);

            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start(audioCtx.currentTime + idx * 0.08);
            osc.stop(audioCtx.currentTime + idx * 0.08 + 0.46);
        });
    };

    const slices = [{
        label: "Audit Contenuto",
        color: "#35776d",
        title: "Verifica Contenuti",
        desc: "Controlla la copertura, la ridondanza e le contraddizioni sui chunk.",
        href: "/contents",
        cta: "Vai a Contenuto"
    }, {
        label: "Pausa Caffè",
        color: "#b85f42",
        title: "Pausa Caffè Meritatissima",
        desc: "L'applicazione gira, il dataset è in ordine: pausa di 10 minuti."
    }, {
        label: "Tagli & Frammenti",
        color: "#2563eb",
        title: "Controllo della Segmentazione",
        desc: "Ispeziona i chunk troppo corti o tagliati a metà frase.",
        href: "/segmentation",
        cta: "Vai a Segmentazione"
    }, {
        label: "Consigli Pro",
        color: "#d97706",
        title: "Suggerimento per la KB",
        desc: [
            "Prova a confrontare le strategie di chunking. Puoi scegliere tra fixed, recursive e semantic.",
            "Attiva la Numeric Guard per non confondere valori numerici diversi con duplicati.",
            "Controlla i chunk sotto i 40 caratteri: potrebbero essere intestazioni o numeri di pagina.",
            "Usa il campione LLM nella segmentazione per verificare se i tagli sono davvero naturali."
        ][Math.floor(Math.random() * 4)],
        href: "/help",
        cta: "Apri l'Help"
    }, {
        label: "Chiedi a Koby",
        color: "#7c3aed",
        title: "Interroga Koby",
        desc: "Apri l'assistente virtuale in basso a destra per qualunque dubbio o domanda.",
        action: () => {
            if (typeof dialog?.close === "function") {
                dialog.close();
            }
            const chatFab = document.getElementById("chatFabBtn");
            const chatPopup = document.getElementById("chatPopup");
            if (chatFab && chatPopup?.hasAttribute("inert")) {
                chatFab.click();
            }
            setTimeout(() => {
                document.getElementById("chatWidgetInput")?.focus();
            }, 50);
        },
        cta: "Apri Koby"
    }, {
        label: "Dimensioni",
        color: "#0f766e",
        title: "Ripasso delle Metriche",
        desc: "Rivedi le definizioni e le formule delle dimensioni di qualità.",
        href: "/dimension",
        cta: "Vai a Dimensioni"
    }, {
        label: "La Meraviglia",
        color: "#d97706",
        title: "Gira la Ruota...",
        desc: "Nessuna contraddizione, zero duplicati e chunk perfetti... o quasi! Andiamo a verificare.",
        href: "/contents",
        cta: "Vai a Contenuto"
    }];

    const ctx = canvas.getContext("2d");
    const cx = canvas.width /2;
    const cy = canvas.height /2;
    const radius = cx - 4;
    const arc = (Math.PI * 2) / slices.length;

    slices.forEach((slice, i) => {
        const start = i * arc - Math.PI / 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, radius, start, start + arc);
        ctx.closePath();
        ctx.fillStyle = slice.color;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();

        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(start + arc / 2);
        ctx.textAlign = 'right';
        ctx.fillStyle = '#ffffff';
        ctx.font = '600 12px system-ui, -apple-system, sans-serif';
        ctx.fillText(slice.label, radius - 16, 4);
        ctx.restore();
    });

    ctx.beginPath();
    ctx.arc(cx, cy, 18, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    let currentRotation = 0;
    let spinning = false;
    openBtn.addEventListener('click', () => dialog.showModal());
    closeBtn?.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
        if (e.target === dialog) dialog.close();
    });

    spinBtn.addEventListener("click", () => {
        if (spinning) return;
        spinning = true;
        spinBtn.disabled = true;
        resultBox.hidden = true;

        const chosenIndex = Math.floor(Math.random() * slices.length);
        const sliceDeg = 360 / slices.length;
        const targetAngle = 360 - (chosenIndex * sliceDeg + sliceDeg / 2);
        const extraTurns = 360 * (5 + Math.floor(Math.random() * 3));
        const delta = ((targetAngle - (currentRotation % 360)) + 360) % 360;
        currentRotation += extraTurns + delta;

        canvas.style.transform = `rotate(${currentRotation}deg)`;
        let lastSliceIndex = -1;
        const trackTicks = () => {
            if (!spinning) return;
            const matrix = new DOMMatrix(getComputedStyle(canvas).transform);
            const angle = (Math.atan2(matrix.b, matrix.a) * (180 / Math.PI) + 360) % 360;
            const currentSlice = Math.floor(angle / sliceDeg);
            if (currentSlice !== lastSliceIndex) {
                playTick();
                lastSliceIndex = currentSlice;
            }
            requestAnimationFrame(trackTicks);
        };
        requestAnimationFrame(trackTicks);

        window.setTimeout(() => {
            const won = slices[chosenIndex];
            resultTitle.textContent = won.title;
            resultDesc.textContent = won.desc;
            resultAction.innerHTML = '';

            if (won.href) {
                const link = document.createElement('a');
                link.href = won.href;
                link.className = 'btn btn-sm btn-outline-primary';
                link.textContent = won.cta;
                resultAction.appendChild(link);
            } else if (won.action) {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'btn btn-sm btn-outline-primary';
                btn.textContent = won.cta;
                btn.addEventListener('click', won.action);
                resultAction.appendChild(btn);
            }

            resultBox.hidden = false;
            spinning = false;
            spinBtn.disabled = false;
            playDing();
        }, 3850);
    });
});
