const ISOLATION_LIMIT = 60;
const RECORD_LIMIT = 59000;
const SAMPLE_RATE = 24000;

export function encodeWav(buffer) {
    const bytes = new ArrayBuffer(44 + buffer.length * 2);
    const view = new DataView(bytes);
    const tag = (offset, name) => {
        for (const [index, char] of Array.from(name).entries()) {
            view.setUint8(offset + index, char.charCodeAt(0));
        }
    };
    tag(0, "RIFF");
    view.setUint32(4, bytes.byteLength - 8, true);
    tag(8, "WAVE");
    tag(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, buffer.sampleRate, true);
    view.setUint32(28, buffer.sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    tag(36, "data");
    view.setUint32(40, bytes.byteLength - 44, true);

    const channels = Array.from({length: buffer.numberOfChannels}, (_, index) => buffer.getChannelData(index));
    for (let frame = 0; frame < buffer.length; frame++) {
        let level = 0;
        for (const channel of channels) level += channel[frame];
        level = Math.max(-1, Math.min(1, level / channels.length));
        view.setInt16(44 + frame * 2, level * (level < 0 ? 32768 : 32767), true);
    }
    return bytes;
}

async function openMicrophone() {
    if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone recording is unavailable in this browser. Open VoiceGen in Chrome or upload a WAV.");
    }
    return navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, autoGainControl: false}});
}

export function setupClone({api, notify, onSaved}) {
    const form = document.querySelector("#clone-form");
    const element = (id) => document.getElementById(`clone-${id}`);
    const mode = element("input");
    const source = element("source");
    const fileInput = element("file");
    const preview = element("playback");
    const isolatedPreview = element("isolated-playback");
    const isolateButton = element("isolate");
    const transcript = element("transcript");
    const language = element("language");
    const name = element("name");

    let sample = null;
    let previewUrl = null;
    let isolatedSample = null;
    let isolatedUrl = null;
    let pending = null;
    let session = null;
    let systemId = null;
    let clockTimer = null;
    let canceledStart = false;
    let whisperInstalled = false;
    let isolationInstalled = false;
    let modelStatusKnown = false;

    function paint() {
        const recording = pending === "recording";
        const waitingForSystem = pending === "starting" && source.value === "system";
        element("upload-fields").hidden = mode.value !== "upload";
        element("record-fields").hidden = mode.value !== "record";
        element("system-help").hidden = source.value !== "system";
        element("sample").hidden = !sample;
        element("discard").disabled = Boolean(pending);
        element("isolation").hidden = !isolatedSample;
        element("isolate-actions").hidden = Boolean(isolatedSample);
        element("isolate-help").hidden = !modelStatusKnown || isolationInstalled;
        isolateButton.textContent = pending === "isolating" ? "Isolating voice…" : "Isolate voice";
        const isolationTooLong = sample && preview.duration > ISOLATION_LIMIT;
        isolateButton.disabled = !sample || !isolationInstalled || Boolean(pending) || Boolean(isolationTooLong);
        element("isolate-limit").hidden = !isolationTooLong || !isolationInstalled;
        element("use-isolated").disabled = Boolean(pending);
        element("discard-isolated").disabled = Boolean(pending);
        element("whisper-help").hidden = !modelStatusKnown || whisperInstalled;
        element("record-label").textContent = recording ? "Stop recording"
            : waitingForSystem ? "Cancel"
            : pending === "starting" ? "Opening source…"
            : pending === "canceling" ? "Canceling…"
            : pending === "encoding" ? "Preparing WAV…" : "Start recording";
        element("record-time").hidden = !recording && !waitingForSystem;
        if (waitingForSystem) element("record-time").textContent = "Starting on macOS…";
        element("record").disabled = Boolean(pending) && !recording && !waitingForSystem;
        element("transcribe").textContent = pending === "transcribing" ? "Transcribing…" : "Auto-transcribe";
        element("transcribe").disabled = !sample || !whisperInstalled || Boolean(pending);
        element("save").textContent = pending === "saving" ? "Saving…" : "Save cloned voice";
        element("save").disabled = !sample || !name.value.trim() || !transcript.value.trim() || Boolean(pending);
        mode.disabled = source.disabled = fileInput.disabled = Boolean(pending);
    }

    function setIsolation(file) {
        isolatedPreview.pause();
        if (isolatedUrl) URL.revokeObjectURL(isolatedUrl);
        isolatedSample = file;
        isolatedUrl = file ? URL.createObjectURL(file) : null;
        if (isolatedUrl) isolatedPreview.src = isolatedUrl;
        else if (isolatedPreview.hasAttribute("src")) {
            isolatedPreview.removeAttribute("src");
            isolatedPreview.load();
        }
    }

    function setSample(file, {keepTranscript = false} = {}) {
        setIsolation(null);
        preview.pause();
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = file ? URL.createObjectURL(file) : null;
        if (previewUrl) preview.src = previewUrl;
        else {
            preview.removeAttribute("src");
            preview.load();
        }
        sample = file;
        if (!keepTranscript) transcript.value = "";
        element("sample-name").textContent = file?.name ?? "";
        paint();
    }

    function startClock() {
        const started = Date.now();
        element("record-time").textContent = "0:00";
        clockTimer = setInterval(() => {
            const seconds = Math.min(59, Math.floor((Date.now() - started) / 1000));
            element("record-time").textContent = `0:${String(seconds).padStart(2, "0")}`;
        }, 250);
    }

    function stopRecording() {
        if (pending === "starting") {
            canceledStart = true;
            pending = "canceling";
            paint();
            return;
        }
        if (systemId && pending === "recording") {
            const id = systemId;
            pending = "encoding";
            paint();
            void api(`/system-recordings/${id}/stop`, {method: "POST"}).catch((error) => {
                if (systemId !== id) return;
                pending = "recording";
                paint();
                notify(error.message, true);
            });
            return;
        }
        if (session?.recorder.state === "recording") {
            pending = "encoding";
            session.recorder.stop();
            paint();
        }
    }

    async function finishRecording(current) {
        clearTimeout(current.limit);
        clearInterval(clockTimer);
        current.stream.getTracks().forEach((track) => track.stop());
        session = null;
        try {
            if (current.failed) return;
            pending = "encoding";
            paint();
            const type = current.recorder.mimeType || current.chunks[0]?.type;
            const clip = new Blob(current.chunks, {type});
            if (!clip.size) throw new Error("The browser did not record any audio.");
            const context = new OfflineAudioContext(1, 1, SAMPLE_RATE);
            const buffer = await context.decodeAudioData(await clip.arrayBuffer());
            if (buffer.duration < 1) throw new Error("Record at least one second of audio.");
            const wav = encodeWav(buffer);
            fileInput.value = "";
            setSample(new File([wav], "Microphone recording.wav", {type: "audio/wav"}));
        } catch (error) {
            notify(error.message || "The recording could not be read.", true);
        } finally {
            pending = null;
            paint();
        }
    }

    async function recordSystemAudio() {
        let path = null;
        try {
            let recording = await api("/system-recordings", {method: "POST"});
            systemId = recording.id;
            path = `/system-recordings/${systemId}`;
            while (!canceledStart) {
                if (recording.status === "failed") throw new Error(recording.error);
                if (recording.status === "ready") {
                    pending = "encoding";
                    paint();
                    const response = await fetch(recording.audio_url, {cache: "no-store"});
                    if (!response.ok) throw new Error("Could not load the system audio recording.");
                    const wav = await response.blob();
                    fileInput.value = "";
                    setSample(new File([wav], "System audio recording.wav", {type: "audio/wav"}));
                    return;
                }
                if (recording.status === "recording" && pending === "starting") {
                    pending = "recording";
                    startClock();
                    paint();
                }
                await new Promise((resolve) => setTimeout(resolve, 450));
                if (!canceledStart) recording = await api(path);
            }
        } catch (error) {
            if (!canceledStart) notify(error.message, true);
        } finally {
            if (path) await api(path, {method: "DELETE"}).catch(() => {});
            clearInterval(clockTimer);
            systemId = null;
            pending = null;
            paint();
        }
    }

    async function startRecording() {
        if (pending) return;
        const selected = source.value;
        let stream;
        pending = "starting";
        canceledStart = false;
        preview.pause();
        isolatedPreview.pause();
        paint();
        if (selected === "system") {
            await recordSystemAudio();
            return;
        }
        try {
            if (typeof MediaRecorder === "undefined") throw new Error("Recording is unavailable in this browser.");
            stream = await openMicrophone();
            if (canceledStart) {
                stream.getTracks().forEach((track) => track.stop());
                pending = null;
                paint();
                return;
            }

            const recorder = new MediaRecorder(stream);
            const current = {stream, recorder, chunks: [], failed: false};
            recorder.addEventListener("dataavailable", ({data}) => {
                if (data.size) current.chunks.push(data);
            });
            recorder.addEventListener("stop", () => finishRecording(current), {once: true});
            recorder.addEventListener("error", () => {
                current.failed = true;
                notify("The browser stopped recording. Try the source again.", true);
            }, {once: true});
            recorder.start();
            session = current;
            pending = "recording";
            startClock();
            current.limit = setTimeout(stopRecording, RECORD_LIMIT);
            stream.getTracks().forEach((track) => track.addEventListener("ended", stopRecording, {once: true}));
            paint();
        } catch (error) {
            stream?.getTracks().forEach((track) => track.stop());
            pending = null;
            paint();
            if (canceledStart) return;
            notify(error.name === "NotAllowedError"
                ? "Recording permission was not granted. Review the browser or macOS permission and try again."
                : error.message, true);
        }
    }

    function audioForm() {
        const data = new FormData();
        data.append("audio", sample);
        data.append("language", language.value);
        return data;
    }

    element("record").addEventListener("click", () => {
        if (pending === "recording" || pending === "starting") stopRecording();
        else startRecording();
    });
    mode.addEventListener("change", paint);
    source.addEventListener("change", paint);
    name.addEventListener("input", paint);
    transcript.addEventListener("input", paint);
    fileInput.addEventListener("change", () => {
        const file = fileInput.files[0];
        if (!file) return;
        if (!file.size) {
            notify("Choose a nonempty WAV file.", true);
            fileInput.value = "";
            return;
        }
        setSample(file);
    });
    element("discard").addEventListener("click", () => {
        fileInput.value = "";
        setSample(null);
    });
    preview.addEventListener("play", () => isolatedPreview.pause());
    preview.addEventListener("durationchange", paint);
    isolatedPreview.addEventListener("play", () => preview.pause());
    isolateButton.addEventListener("click", async () => {
        const data = new FormData();
        data.append("audio", sample);
        pending = "isolating";
        paint();
        try {
            const wav = await api("/isolations", {method: "POST", body: data, asBlob: true});
            setIsolation(new File([wav], "Isolated dialogue.wav", {type: "audio/wav"}));
            notify("Isolated preview ready.");
        } catch (error) {
            notify(error.message, true);
        } finally {
            pending = null;
            paint();
        }
    });
    element("use-isolated").addEventListener("click", () => {
        fileInput.value = "";
        setSample(isolatedSample, {keepTranscript: true});
        isolateButton.focus({preventScroll: true});
        notify(transcript.value.trim() ? "Using isolated audio. Check the transcript against this version." : "Using isolated audio.");
    });
    element("discard-isolated").addEventListener("click", () => {
        setIsolation(null);
        paint();
        isolateButton.focus({preventScroll: true});
    });
    element("transcribe").addEventListener("click", async () => {
        const original = transcript.value;
        const selectedLanguage = language.value;
        const data = audioForm();
        pending = "transcribing";
        paint();
        try {
            const result = await api("/transcriptions", {method: "POST", body: data});
            if (transcript.value !== original || language.value !== selectedLanguage) {
                notify("The transcript or language changed while transcribing. Your edits were kept.");
                return;
            }
            transcript.value = result.text;
            if (selectedLanguage === "auto" && result.language !== "auto") language.value = result.language;
            transcript.focus({preventScroll: true});
            notify("Transcript ready for review.");
        } catch (error) {
            notify(error.message, true);
        } finally {
            pending = null;
            paint();
        }
    });
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (pending || !sample) return;
        const data = audioForm();
        data.append("name", name.value);
        data.append("transcript", transcript.value);
        pending = "saving";
        paint();
        try {
            const voice = await api("/voices/clone", {method: "POST", body: data});
            onSaved(voice);
            form.reset();
            setSample(null);
            notify(`Saved “${voice.name}”.`);
        } catch (error) {
            notify(error.message, true);
        } finally {
            pending = null;
            paint();
        }
    });
    window.addEventListener("pagehide", () => {
        canceledStart = true;
        session?.stream.getTracks().forEach((track) => track.stop());
        if (systemId) {
            void fetch(`/api/v1/system-recordings/${systemId}`, {method: "DELETE", keepalive: true}).catch(() => {});
        }
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        if (isolatedUrl) URL.revokeObjectURL(isolatedUrl);
    });

    return {
        stopRecording,
        updateStatus(status) {
            modelStatusKnown = Boolean(status);
            whisperInstalled = Boolean(status?.transcription_model?.installed);
            isolationInstalled = Boolean(status?.isolation_model?.installed);
            paint();
        },
    };
}
