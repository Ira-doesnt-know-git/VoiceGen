const activeStates = new Set(["preparing", "downloading", "verifying", "installing"]);
const labels = {
    missing: "Not downloaded", ready: "Ready", "setup-needed": "Runtime setup needed",
    preparing: "Preparing download", downloading: "Downloading", verifying: "Checking files",
    installing: "Installing runtime", cancelled: "Paused", interrupted: "Interrupted", error: "Download failed",
};

function bytes(value) {
    if (value >= 1e9) return `${(value / 1e9).toFixed(2)} GB`;
    if (value >= 1e6) return `${(value / 1e6).toFixed(1)} MB`;
    return `${Math.max(0, value / 1e3).toFixed(0)} KB`;
}

export function setupModels({api, notify, refresh}) {
    const cards = new Map();
    const pending = new Set();
    let inventory = null;

    async function act(model) {
        pending.add(model.id);
        paint(inventory);
        try {
            const cancel = activeStates.has(model.status);
            await api(`/models/${model.id}/download`, {method: cancel ? "DELETE" : "POST"});
            if (cancel) notify("Download cancelled. Partial files kept for Resume.");
            await refresh();
        } catch (error) {
            notify(error.message, true);
        } finally {
            pending.delete(model.id);
            paint(inventory);
        }
    }

    function create(model) {
        const node = document.createElement("article");
        node.className = "model-card";
        node.innerHTML = `
            <div class="model-card-heading"><h2></h2><span class="model-state"></span></div>
            <p class="model-purpose"></p>
            <div class="model-transfer" hidden>
                <progress max="1" value="0"></progress>
                <div class="model-progress-text"><span class="model-bytes"></span><span class="model-speed"></span></div>
                <p class="model-file"></p>
            </div>
            <p class="model-error" role="status" hidden></p>
            <div class="model-card-footer"><div><span class="model-size"></span><a target="_blank" rel="noopener">Hugging Face</a></div><button type="button" class="button secondary"></button></div>`;
        node.querySelector("h2").textContent = model.name;
        node.querySelector(".model-purpose").textContent = model.purpose;
        const link = node.querySelector("a");
        link.href = `https://huggingface.co/${model.repository}`;
        link.setAttribute("aria-label", `${model.name} on Hugging Face`);
        node.querySelector("progress").setAttribute("aria-label", `${model.name} download progress`);
        if (model.id === "drama") {
            const credit = document.createElement("p");
            credit.className = "model-credit";
            credit.textContent = "Built with Fish Audio";
            node.append(credit);
        }
        document.querySelector("#model-cards").append(node);
        cards.set(model.id, node);
        return node;
    }

    function paint(data) {
        if (!data) return;
        inventory = data;
        const busy = data.models.some((model) => activeStates.has(model.status));
        document.querySelector("#models-disk").textContent = `${bytes(data.free_bytes)} available on disk`;
        const ready = data.models.filter((model) => model.status === "ready").length;
        document.querySelector("#model-status").textContent = `Models · ${ready}/${data.models.length} ready`;
        document.querySelector(".model-status").classList.toggle("ready", ready === data.models.length);
        for (const model of data.models) {
            const node = cards.get(model.id) ?? create(model);
            const active = activeStates.has(model.status);
            node.dataset.status = model.status;
            const status = node.querySelector(".model-state");
            status.textContent = labels[model.status] ?? model.status;
            const button = node.querySelector("button");
            button.hidden = model.status === "ready";
            button.textContent = active ? "Cancel" : model.status === "error" ? "Retry"
                : ["cancelled", "interrupted"].includes(model.status) ? "Resume"
                : model.status === "setup-needed" ? "Install runtime" : "Download";
            button.setAttribute("aria-label", `${button.textContent} ${model.name}`);
            button.disabled = pending.has(model.id) || (busy && !active);
            button.onclick = () => void act(model);
            const transfer = node.querySelector(".model-transfer");
            transfer.hidden = !active && !["cancelled", "interrupted", "error"].includes(model.status);
            const progress = node.querySelector("progress");
            if (["preparing", "installing"].includes(model.status)) progress.removeAttribute("value");
            else progress.value = Math.min(1, model.downloaded_bytes / Math.max(model.total_bytes, 1));
            node.querySelector(".model-bytes").textContent = `${bytes(model.downloaded_bytes)} / ${bytes(model.total_bytes)}`;
            node.querySelector(".model-speed").textContent = model.bytes_per_second > 0 ? `${bytes(model.bytes_per_second)}/s` : "";
            node.querySelector(".model-file").textContent = model.current_file ?? (model.status === "installing" ? "Setting up the local Python runtime…" : "");
            node.querySelector(".model-size").textContent = `${model.size_estimated ? "About " : ""}${bytes(model.total_bytes)}`;
            const error = node.querySelector(".model-error");
            error.hidden = !model.error;
            error.textContent = model.error ?? "";
        }
    }

    return {paint, get busy() { return inventory?.models.some((model) => activeStates.has(model.status)) ?? false; }};
}
