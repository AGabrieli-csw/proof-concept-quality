/*
    JS per la gestione della chat con l'assistente virtuale.
*/

document.addEventListener("DOMContentLoaded", () => {
    const container = document.querySelector(".chat-widget-container");
    const popup = document.getElementById("chatPopup");
    const fabBtn = document.getElementById("chatFabBtn");
    const closeBtn = document.getElementById("chatCloseBtn");
    const chatInput = document.getElementById("chatWidgetInput");
    const chatForm = document.getElementById("chatWidgetForm");
    const messagesBox = document.getElementById("chatMessages");
    const sendBtn = document.getElementById("chatSendBtn");

    if (!container || !popup || !fabBtn || !closeBtn || !chatInput || !chatForm || !messagesBox || !sendBtn) {
        return;
    }

    const conversation = [];
    let isSending = false;

    const scrollToBottom = (force = false) => {
        const distanceFromBottom = messagesBox.scrollHeight - messagesBox.scrollTop - messagesBox.clientHeight;
        if (force || distanceFromBottom < 60) {
            messagesBox.scrollTop = messagesBox.scrollHeight;
        }
    };

    const addMessage = (role, text) => {
        const bubble = document.createElement("div");
        bubble.className = `chat-bubble ${role}`;

        const sender = document.createElement("div");
        sender.className = "bubble-sender";
        sender.textContent = role === "user" ? "Tu" : "Koby";

        const content = document.createElement("div");
        content.className = "bubble-text";
        content.textContent = text;

        const time = document.createElement("span");
        time.className = "bubble-time";
        time.textContent = new Date().toLocaleTimeString("it-IT", { 
            hour: "2-digit", minute: "2-digit" 
        });

        bubble.append(sender, content, time);
        messagesBox.appendChild(bubble);
        scrollToBottom(true);
        return content;
    };

    const toggleChat = (forceClose = false) => {
        const isCurrentlyOpen = container.classList.contains("is-open");
        const shouldOpen = !isCurrentlyOpen && !forceClose;

        if (shouldOpen) {
            container.classList.add("is-open");
            popup.removeAttribute("inert");
            fabBtn.setAttribute("aria-expanded", "true");
            setTimeout(() => chatInput.focus(), 150);
        } else {
            if (document.activeElement && popup.contains(document.activeElement)) {
                fabBtn.focus();
            }
            container.classList.remove("is-open");
            popup.setAttribute("inert", "");
            fabBtn.setAttribute("aria-expanded", "false");
        }
    };

    fabBtn.addEventListener("click", () => toggleChat());
    closeBtn.addEventListener("click", () => toggleChat(true));

    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && container.classList.contains("is-open")) {
            toggleChat(true);
        }
    });

    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            chatForm.requestSubmit();
        }
    });

    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = chatInput.value.trim();
        if (!text || isSending) return;

        addMessage("user", text);
        conversation.push({
            role: "user",
            content: text
        });
        chatInput.value = "";
        isSending = true;
        sendBtn.disabled = true;

        const answer = addMessage("assistant", "");
        answer.classList.add("is-thinking");
        answer.setAttribute("role", "status");
        answer.setAttribute("aria-label", "L'assistente sta preparando una risposta");

        const typingIndicator = document.createElement("span");
        typingIndicator.className = "typing-indicator";
        typingIndicator.setAttribute("aria-hidden", "true");
        typingIndicator.append(
            document.createElement("span"),
            document.createElement("span"),
            document.createElement("span")
        );
        answer.appendChild(typingIndicator);

        try {
            const response = await fetch("/chat", {
                method: "POST",
                headers: { 
                    "Content-Type": "application/json" 
                },
                body: JSON.stringify({ 
                    messages: conversation 
                })
            });

            if (!response.ok) {
                const error = await response.json().catch(() => ({}));
                throw new Error(error.error || `Errore del server (${response.status}).`);
            }
            if (!response.body) {
                throw new Error("Il server non ha avviato lo streaming della risposta.");
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let fullAnswer = "";

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                const chunk = decoder.decode(value, { 
                    stream: true 
                });
                if (chunk) {
                    fullAnswer += chunk;
                    answer.classList.remove("is-thinking");
                    answer.classList.add("is-streaming");
                    answer.removeAttribute("aria-label");
                    answer.removeAttribute("role");
                    answer.textContent = fullAnswer;
                    scrollToBottom();
                }
            }
            fullAnswer += decoder.decode();
            answer.classList.remove("is-thinking", "is-streaming");
            answer.removeAttribute("aria-label");
            answer.removeAttribute("role");
            answer.textContent = fullAnswer || "Non ho ricevuto una risposta.";
            conversation.push({ role: "assistant", content: answer.textContent });
            scrollToBottom();
        } catch (error) {
            // Rimuovo il messaggio senza risposta
            conversation.pop();
            answer.classList.remove("is-thinking", "is-streaming");
            answer.removeAttribute("aria-label");
            answer.removeAttribute("role");
            answer.textContent = error.messages || "Non riesco a contattare l'assistente."
        } finally {
            isSending = false;
            sendBtn.disabled = false;
            if (container.classList.contains("is-open")) {
                chatInput.focus();
            }
        }
    });
});

