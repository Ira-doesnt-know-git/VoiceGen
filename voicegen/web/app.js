import {setupClone} from "./clone.js?v=long-reference";
import {setupModels} from "./models.js?v=model-downloads";

const icons = {
    tune: '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="10" cy="18" r="2"/>',
    mic: '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11v1a7 7 0 0 0 14 0v-1M12 19v3m-3 0h6"/>',
    clone: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M4 15V6a2 2 0 0 1 2-2h9"/>',
    cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M10 10h4v4h-4zM9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
    wave: '<path d="M3 10v4m4-7v10m5-15v20m5-15v10m4-7v4"/>',
    wand: '<path d="m4 20 12-12 3 3L7 23zM13 11l3 3M6 3v4M4 5h4m7-4v4m-2-2h4m3 12v4m-2-2h4"/>',
    play: '<path d="m9 5 11 7-11 7Z" fill="currentColor" stroke="none"/>',
    pause: '<path d="M9 5v14m6-14v14" stroke-width="3"/>',
    trash: '<path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 3v6m4-6v6"/>',
    arrow: '<path d="M12 3v12m-5-5 5 5 5-5M5 16v4h14v-4"/>',
    close: '<path d="m6 6 12 12M6 18 18 6"/>',
};

const $ = (selector) => document.querySelector(selector);
const languages = ["Auto", "Chinese", "English", "French", "German", "Italian", "Japanese", "Korean", "Portuguese", "Russian", "Spanish"];
const dateFormat = new Intl.DateTimeFormat(undefined, {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});
const state = { mode: "design", voices: [], takes: [], status: null, selectedVoice: "" };
const modelNames = { "qwen3-tts": "Qwen3-TTS", "drama-3": "Drama-3" };
const takeRows = new Map();
const suggestionFields = {
    description: {
        output: $("#design-prompt"), source: $("#design-text"),
        emptyHint: "Enter an audition script first", success: "Voice description drafted.",
    },
    script: {
        output: $("#design-text"), source: $("#design-prompt"),
        emptyHint: "Enter a voice description first", success: "Audition script drafted.",
    },
    speech: {
        output: $("#speech-text"),
        emptyHint: "Choose a saved voice first", success: "Script drafted.",
    },
};
const languageField = $("#design-language");
const genderField = $("#design-gender");
const audio = new Audio();
let activeId = null;
let saveTarget = null;
let pendingSuggestion = null;
let toastTimer;
let refreshVersion = 0;
let librarySignature = "";

function icon(name) {
    return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
}

function element(tag, classes, content) {
    const node = document.createElement(tag);
    if (classes) node.className = classes;
    if (content !== undefined) node.textContent = content;
    return node;
}

document.querySelectorAll("[data-icon]").forEach((node) => {
    node.innerHTML = icon(node.dataset.icon);
});

document.querySelectorAll("select[name=language]").forEach((select) => {
    languages.forEach((language) => select.add(new Option(language, language.toLowerCase())));
});

async function api(path, options = {}) {
    const { method = "GET", body, asBlob = false } = options;
    const multipart = body instanceof FormData;
    const response = await fetch(`/api/v1${path}`, {
        method,
        cache: "no-store",
        headers: body && !multipart ? { "Content-Type": "application/json" } : undefined,
        body: multipart ? body : body ? JSON.stringify(body) : undefined,
    });
    if (response.status === 204) return null;
    if (response.ok && asBlob) return response.blob();
    const data = await response.json();
    if (!response.ok) {
        const detail = Array.isArray(data.detail)
            ? data.detail.map((error) => `${error.loc.at(-1)} · ${error.msg}`).join(" ")
            : data.detail;
        throw new Error(detail || `VoiceGen returned ${response.status}.`);
    }
    return data;
}

function notify(message, error = false) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.toggle("error", error);
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.hidden = true; }, error ? 7500 : 2900);
}

function paintModelStatus() {
    const currentModel = {design: "design", speech: "base"}[state.mode];
    const drama = currentModel && $(`#${state.mode}-model`).value === "drama-3";
    const missing = state.status && currentModel && !modelReady(state.mode, currentModel);
    const notice = $("#model-notice");
    notice.hidden = !missing;
    if (missing) {
        const modelName = drama ? "Drama-3" : currentModel === "design" ? "VoiceDesign" : "Base";
        if (notice.dataset.model !== modelName) {
            const open = element("button", "models-link", "Open Models");
            open.type = "button";
            open.onclick = () => showTab("models");
            notice.replaceChildren(document.createTextNode(`${modelName} is not ready. `), open);
            notice.dataset.model = modelName;
        }
    }
    updateDramaControls();
    updateSubmitButtons();
    updateSuggestionButtons();
    clone.updateStatus(state.status);
}

function modelReady(mode, qwenKind) {
    return $(`#${mode}-model`).value === "drama-3"
        ? state.status?.drama_model?.installed : state.status?.models[qwenKind]?.installed;
}

function updateDramaControls() {
    const drama = $("#speech-model").value === "drama-3";
    const secondVoice = $("#speech-second-voice");
    $("#second-voice-field").hidden = !drama;
    secondVoice.disabled = !drama || !state.voices.length;
    $("#drama-delivery-help").hidden = !drama;
    $("#drama-speaker-help").hidden = !drama || !secondVoice.value;
}

function updateSubmitButtons() {
    for (const [mode, model] of [["design", "design"], ["speech", "base"]]) {
        const form = $(`#${mode}-form`);
        form.querySelector("button[type=submit]").disabled =
            form.dataset.pending === "true" ||
            !modelReady(mode, model) ||
            (mode === "speech" && !state.selectedVoice);
    }
}

function suggestionInputs(fieldName) {
    if (fieldName === "speech") {
        const voice = state.voices.find(({id}) => id === state.selectedVoice);
        const language = $("#speech-language").value;
        return {
            voiceId: voice?.id,
            body: {
                target: "script",
                source: voice ? voice.prompt.trim() || "Match the register and cadence of the saved voice." : "",
                language: language === "auto" ? voice?.language ?? "auto" : language,
                reference_text: voice?.reference_text.slice(0, 350),
            },
        };
    }
    return {
        body: {
            target: fieldName,
            source: suggestionFields[fieldName].source.value.trim(),
            language: languageField.value,
            gender: fieldName === "description" ? genderField.value : null,
        },
    };
}

function updateSuggestionButtons() {
    const modelReady = state.status?.suggestion_model?.installed;
    document.querySelectorAll(".suggestion-notice").forEach((notice) => {
        notice.hidden = !state.status || modelReady;
    });
    for (const [target, field] of Object.entries(suggestionFields)) {
        const button = field.button;
        const busy = pendingSuggestion === target;
        const hasSource = Boolean(suggestionInputs(target).body.source);
        button.disabled = !modelReady || Boolean(pendingSuggestion) || !hasSource;
        button.title = hasSource ? button.getAttribute("aria-label") : field.emptyHint;
        button.setAttribute("aria-busy", String(busy));
        button.querySelector(".suggest-label").textContent = busy ? "Drafting…" : "Suggest";
    }
}

for (const [target, field] of Object.entries(suggestionFields)) {
    field.button = $(`[data-suggest="${target}"]`);
    const undo = $(`[data-undo="${target}"]`);
    let previousValue = null;
    field.output.addEventListener("input", () => {
        previousValue = null;
        undo.hidden = true;
        updateSuggestionButtons();
    });
    undo.addEventListener("click", () => {
        if (previousValue === null) return;
        field.output.value = previousValue;
        previousValue = null;
        undo.hidden = true;
        field.output.focus({preventScroll: true});
        updateSuggestionButtons();
    });
    field.button.addEventListener("click", async () => {
        const inputs = suggestionInputs(target);
        const original = field.output.value;
        const signature = JSON.stringify(inputs);
        pendingSuggestion = target;
        updateSuggestionButtons();
        try {
            const result = await api("/suggestions", {
                method: "POST", body: inputs.body,
            });
            if (field.output.value !== original || JSON.stringify(suggestionInputs(target)) !== signature) {
                notify("The inputs changed while drafting. Select Suggest again for the current text.");
                return;
            }
            previousValue = original;
            field.output.value = result.text;
            undo.hidden = false;
            notify(field.success);
        } catch (error) {
            notify(error.message, true);
        } finally {
            pendingSuggestion = null;
            updateSuggestionButtons();
        }
    });
}

function clock(seconds) {
    const whole = Math.floor(seconds);
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function iconButton(classes, name, label, action) {
    const button = element("button", `icon-button ${classes}`.trim());
    button.type = "button";
    button.title = label;
    button.setAttribute("aria-label", label);
    button.innerHTML = icon(name);
    button.addEventListener("click", action);
    return button;
}

function syncPlaybackState() {
    document.querySelectorAll("[data-play-id]").forEach((button) => {
        const playing = button.dataset.playId === activeId && !audio.paused && !audio.ended;
        if (button.dataset.playing !== String(playing)) {
            const label = `${playing ? "Pause" : "Play"} ${button.dataset.playLabel}`;
            button.dataset.playing = String(playing);
            button.innerHTML = icon(playing ? "pause" : "play");
            button.title = label;
            button.setAttribute("aria-label", label);
        }
    });
    for (const [id, row] of takeRows) {
        row.node.classList.toggle("playing", id === activeId && !audio.paused && !audio.ended);
    }
}

function selectAudio(item) {
    if (activeId === item.id) return;
    const previous = activeId;
    audio.pause();
    activeId = item.id;
    audio.src = item.audio_url;
    updateWaveform(previous);
    syncPlaybackState();
}

function releaseAudio(id) {
    if (activeId !== id) return;
    audio.pause();
    activeId = null;
    audio.removeAttribute("src");
    audio.load();
    syncPlaybackState();
    updateWaveform(id);
}

function playButton(item, classes, label) {
    const button = iconButton(classes, "play", `Play ${label}`, async () => {
        if (activeId === item.id && !audio.paused && !audio.ended) {
            audio.pause();
            return;
        }
        selectAudio(item);
        try {
            await audio.play();
        } catch (error) {
            if (error.name !== "AbortError") notify("Could not play this WAV file.", true);
        }
    });
    button.dataset.playId = item.id;
    button.dataset.playLabel = label;
    return button;
}

function drawWaveform(canvas, waveform, progress) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const context = canvas.getContext("2d");
    context.scale(scale, scale);
    const step = width / waveform.length;
    const bar = Math.max(1, Math.min(3, step * .55));
    for (const [index, peak] of waveform.entries()) {
        const reach = 2 + Math.sqrt(peak) * (height - 5);
        context.fillStyle = index * step < progress * width ? "#c9b8ff" : "#615784";
        context.fillRect(index * step + (step - bar) / 2, (height - reach) / 2, bar, reach);
    }
}

function updateWaveform(id) {
    const row = takeRows.get(id);
    if (!row?.canvas) return;
    const elapsed = id === activeId ? Math.min(audio.currentTime, row.take.duration_seconds) : 0;
    row.time.textContent = id === activeId && elapsed > 0
        ? `${clock(elapsed)} / ${clock(row.take.duration_seconds)}`
        : clock(row.take.duration_seconds);
    if (!row.seek.matches(":active")) row.seek.value = String(elapsed);
    drawWaveform(row.canvas, row.take.waveform, elapsed / row.take.duration_seconds);
}

const waveformResize = new ResizeObserver((entries) => {
    entries.forEach(({ target }) => updateWaveform(target.dataset.takeId));
});

["play", "pause", "ended"].forEach((event) => audio.addEventListener(event, syncPlaybackState));
["timeupdate", "seeked", "loadedmetadata"].forEach((event) => {
    audio.addEventListener(event, () => updateWaveform(activeId));
});

function updateLibrary() {
    if (!state.voices.some((voice) => voice.id === state.selectedVoice)) {
        state.selectedVoice = state.voices[0]?.id ?? "";
    }
    const signature = JSON.stringify([state.voices, state.selectedVoice]);
    if (signature === librarySignature) return;
    librarySignature = signature;
    updateSuggestionButtons();
    const list = $("#voice-library");
    const voiceSelect = $("#speech-voice");
    const secondVoice = $("#speech-second-voice");
    const secondValue = secondVoice.value;
    $("#voice-count").textContent = state.voices.length;
    voiceSelect.replaceChildren();
    secondVoice.replaceChildren(new Option("None", ""));
    if (!state.voices.length) {
        list.replaceChildren(element("p", "library-empty", "Save an audition to add your first voice."));
        voiceSelect.add(new Option("No saved voices yet", ""));
        voiceSelect.disabled = true;
        updateDramaControls();
        return;
    }
    list.replaceChildren();
    for (const voice of state.voices) {
        voiceSelect.add(new Option(voice.name, voice.id));
        secondVoice.add(new Option(voice.name, voice.id));
        const row = element("div", "voice-row");
        row.classList.toggle("selected", state.selectedVoice === voice.id);
        const choose = element("button", "voice-choice");
        choose.type = "button";
        choose.title = `Generate audio with ${voice.name}`;
        const symbol = element("span", "voice-symbol");
        symbol.innerHTML = icon("wave");
        choose.append(symbol, element("span", "voice-name", voice.name));
        choose.addEventListener("click", () => {
            state.selectedVoice = voice.id;
            showTab("speech");
            $("#speech-voice").focus({preventScroll: true});
        });
        const remove = iconButton("", "trash", `Delete ${voice.name}`, async () => {
            if (!window.confirm(`Delete “${voice.name}” from your saved voices?`)) return;
            try {
                await api(`/voices/${voice.id}`, { method: "DELETE" });
                releaseAudio(voice.id);
                state.voices = state.voices.filter((item) => item.id !== voice.id);
                updateLibrary();
                updateSubmitButtons();
                notify("Voice deleted.");
                await refresh();
            } catch (error) {
                notify(error.message, true);
            }
        });
        row.append(choose, playButton(voice, "", `${voice.name} reference`), remove);
        list.append(row);
    }
    voiceSelect.value = state.selectedVoice;
    voiceSelect.disabled = false;
    if (state.voices.some(({id}) => id === secondValue)) secondVoice.value = secondValue;
    updateDramaControls();
    syncPlaybackState();
}

async function discardTake(take, button) {
    button.disabled = true;
    try {
        await api(`/takes/${take.id}`, {method: "DELETE"});
        releaseAudio(take.id);
        state.takes = state.takes.filter((item) => item.id !== take.id);
        updateTakes();
        await refresh();
    } catch (error) {
        notify(error.message, true);
        button.disabled = false;
    }
}

function takeCard(take) {
    const node = element("article", "take");
    const header = element("div", "take-header");
    const headline = take.mode === "design" ? take.prompt : [take.voice_name, take.second_voice_name].filter(Boolean).join(" / ");
    header.append(element("h3", "", headline || "Audio take"));
    if (take.status === "ready") {
        const timestamp = element("time", "metadata", dateFormat.format(new Date(take.created_at)));
        timestamp.dateTime = take.created_at;
        timestamp.title = `Generated in ${take.generation_seconds.toFixed(1)} seconds`;
        header.append(timestamp);
    } else {
        const labels = { queued: "Queued", running: "Generating", failed: "Failed" };
        const progress = element("div", "take-progress");
        progress.append(element("span", `take-state ${take.status}`, labels[take.status]));
        if (take.status === "queued" || take.status === "running") {
            const label = take.status === "queued" ? "Remove from queue" : "Cancel generation";
            progress.append(iconButton("cancel-take", "close", label, (event) => discardTake(take, event.currentTarget)));
        }
        header.append(progress);
    }
    const script = element("div", "take-script");
    script.append(element("p", "take-text", take.text), iconButton("", "clone", "Copy text", async () => {
        try {
            await navigator.clipboard.writeText(take.text);
            notify("Text copied.");
        } catch {
            notify("Could not copy the take text.", true);
        }
    }));
    node.append(header, script);
    if (take.error) node.append(element("p", "field-error", take.error));

    const row = { node, take, canvas: null };
    if (take.status === "ready") {
        const player = element("div", "take-player");
        const waveform = element("div", "waveform");
        const canvas = element("canvas");
        waveform.dataset.takeId = take.id;
        canvas.setAttribute("aria-hidden", "true");
        const seek = element("input");
        seek.type = "range";
        seek.min = "0";
        seek.max = String(take.duration_seconds);
        seek.step = "0.01";
        seek.value = "0";
        seek.setAttribute("aria-label", "Seek in audio");
        seek.addEventListener("input", () => {
            selectAudio(take);
            audio.currentTime = Number(seek.value);
            updateWaveform(take.id);
        });
        waveform.append(canvas, seek);
        const time = element("span", "play-time", clock(take.duration_seconds));
        player.append(playButton(take, "play", "take"), waveform, time);
        node.append(player);
        waveformResize.observe(waveform);
        Object.assign(row, { canvas, seek, time, waveform });
    }

    if (take.status === "ready" || take.status === "failed") {
        const actions = element("div", "take-actions");
        actions.append(element("span", "take-model", modelNames[take.model] ?? modelNames["qwen3-tts"]));
        if (take.mode === "design" && take.status === "ready") {
            const save = element("button", "take-action save", "Save as voice");
            save.type = "button";
            save.addEventListener("click", () => {
                saveTarget = take.id;
                $("#save-form").reset();
                $("#save-error").hidden = true;
                const drama = take.model === "drama-3";
                const transcript = $("#save-transcript");
                $("#save-transcript-field").hidden = !drama;
                transcript.disabled = !drama;
                transcript.required = drama;
                if (drama) transcript.value = take.text.replace(/\[[^\]]*\]\s*/g, "").trim();
                $("#save-dialog").showModal();
            });
            actions.append(save);
        }
        if (take.status === "ready") {
            const download = element("a", "take-action", "Download WAV");
            download.href = `${take.audio_url}?download=true`;
            actions.append(download);
        }
        const discard = element("button", "take-action discard", "Discard");
        discard.type = "button";
        discard.addEventListener("click", () => discardTake(take, discard));
        actions.append(discard);
        node.append(actions);
    }
    return row;
}

function updateTakes() {
    const active = new Set(state.takes.map(({ id }) => id));
    for (const [id, row] of takeRows) {
        if (!active.has(id)) {
            if (row.waveform) waveformResize.unobserve(row.waveform);
            row.node.remove();
            takeRows.delete(id);
            releaseAudio(id);
        }
    }
    for (const mode of ["design", "speech"]) {
        const takes = state.takes.filter((take) => take.mode === mode);
        const list = $(`#${mode}-takes`);
        $(`#${mode}-count`).textContent = `${takes.length} ${takes.length === 1 ? "take" : "takes"}`;
        if (!takes.length) {
            if (list.firstElementChild?.classList.contains("empty-takes")) continue;
            const empty = element("div", "empty-takes");
            const symbol = element("span");
            symbol.innerHTML = icon("wave");
            const title = mode === "design" ? "No auditions yet" : "No audio yet";
            const hint = mode === "design"
                ? "Generate a take to hear how your voice direction sounds."
                : "Your generated takes will appear here for playback and comparison.";
            empty.append(symbol, element("h3", "", title), element("p", "", hint));
            list.replaceChildren(empty);
            continue;
        }
        list.querySelector(".empty-takes")?.remove();
        let next = list.firstElementChild;
        for (const take of takes) {
            let row = takeRows.get(take.id);
            if (!row || row.take.status !== take.status) {
                const current = row;
                row = takeCard(take);
                takeRows.set(take.id, row);
                if (current?.node === next) next = next.nextElementSibling;
                if (current?.waveform) waveformResize.unobserve(current.waveform);
                current?.node.remove();
            }
            if (row.node === next) {
                next = next.nextElementSibling;
            } else {
                list.insertBefore(row.node, next);
            }
        }
    }
    syncPlaybackState();
}

function showTab(mode) {
    const changed = mode !== state.mode;
    if (changed && state.mode === "clone") clone.stopRecording();
    state.mode = mode;
    for (const tab of workspaceTabs) {
        const selected = tab.dataset.tab === mode;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected || (mode === "models" && tab.dataset.tab === "design") ? 0 : -1;
        document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
    }
    $("#models-panel").hidden = mode !== "models";
    $("#models-open").setAttribute("aria-expanded", String(mode === "models"));
    if (mode === "speech") history.replaceState(null, "", "#generate");
    else if (mode === "clone") history.replaceState(null, "", "#clone");
    else if (mode === "models") history.replaceState(null, "", "#models");
    else if (location.hash) history.replaceState(null, "", location.pathname);
    updateLibrary();
    paintModelStatus();
    if (changed) window.scrollTo({top: 0});
}

const workspaceTabs = Array.from(document.querySelectorAll("[role=tab]"));
$("#models-open").addEventListener("click", () => showTab("models"));
document.querySelectorAll("[data-open-models]").forEach((link) => link.addEventListener("click", (event) => {
    event.preventDefault();
    showTab("models");
}));
workspaceTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => showTab(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
        if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const offset = event.key === "ArrowRight" ? 1 : -1;
        const next = event.key === "Home" ? 0 : event.key === "End" ? workspaceTabs.length - 1
            : (index + offset + workspaceTabs.length) % workspaceTabs.length;
        showTab(workspaceTabs[next].dataset.tab);
        workspaceTabs[next].focus();
    });
});

$("#speech-voice").addEventListener("change", (event) => {
    state.selectedVoice = event.target.value;
    updateLibrary();
    updateSubmitButtons();
});

$("#speech-second-voice").addEventListener("change", updateDramaControls);
for (const mode of ["design", "speech"]) {
    $(`#${mode}-model`).addEventListener("change", paintModelStatus);
}

for (const [mode, route] of [["design", "/designs"], ["speech", "/generations"]]) {
    const form = $(`#${mode}-form`);
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (form.dataset.pending === "true") return;
        form.dataset.pending = "true";
        updateSubmitButtons();
        try {
            const body = Object.fromEntries(new FormData(form));
            if (!body.second_voice_id) delete body.second_voice_id;
            const take = await api(route, {
                method: "POST", body,
            });
            if (!state.takes.some((item) => item.id === take.id)) {
                state.takes.unshift(take);
                updateTakes();
            }
            await refresh();
        } catch (error) {
            notify(error.message, true);
        } finally {
            form.dataset.pending = "false";
            updateSubmitButtons();
        }
    });
}

function addSavedVoice(voice) {
    state.voices = [...state.voices.filter((item) => item.id !== voice.id), voice]
        .sort((a, b) => a.name.localeCompare(b.name));
    state.selectedVoice = voice.id;
    updateLibrary();
    updateSubmitButtons();
}

$("#save-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const submit = form.querySelector("button[type=submit]");
    const errorBox = $("#save-error");
    submit.disabled = true;
    errorBox.hidden = true;
    try {
        const voice = await api("/voices", {
            method: "POST", body: { take_id: saveTarget, ...Object.fromEntries(new FormData(form)) },
        });
        addSavedVoice(voice);
        $("#save-dialog").close();
        notify(`Saved “${voice.name}”.`);
        await refresh();
    } catch (error) {
        errorBox.textContent = error.message;
        errorBox.hidden = false;
    } finally {
        submit.disabled = false;
    }
});
$("#save-form [data-close]").addEventListener("click", () => $("#save-dialog").close());

async function refresh() {
    const version = ++refreshVersion;
    const errorBox = $("#service-error");
    try {
        const [status, voices, takes, inventory] = await Promise.all([api("/status"), api("/voices"), api("/takes"), api("/models")]);
        if (version !== refreshVersion) return;
        if (state.voices.some((voice) => voice.id === activeId) && !voices.some((voice) => voice.id === activeId)) {
            releaseAudio(activeId);
        }
        Object.assign(state, { status, voices, takes });
        models.paint(inventory);
        errorBox.hidden = true;
        paintModelStatus();
        updateLibrary();
        updateTakes();
        updateSubmitButtons();
    } catch (error) {
        if (version !== refreshVersion) return;
        errorBox.textContent = `Could not reach VoiceGen. ${error.message}`;
        errorBox.hidden = false;
    }
}

async function poll() {
    await refresh();
    const running = state.takes.some((take) => take.status === "running" || take.status === "queued");
    setTimeout(poll, running || models.busy ? 850 : 3000);
}

const clone = setupClone({
    api, notify,
    onSaved(voice) {
        addSavedVoice(voice);
        void refresh();
    },
});
const models = setupModels({api, notify, refresh});

updateTakes();
showTab({"#generate": "speech", "#clone": "clone", "#models": "models"}[location.hash] ?? "design");
poll();
