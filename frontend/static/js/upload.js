(() => {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("csv-input");
    const fileStatus = document.getElementById("file-status");
    const groqKeyInput = document.getElementById("groq-api-key");
    const targetSelect = document.getElementById("target-column");
    const startBtn = document.getElementById("start-analysis-btn");
    const statusMessage = document.getElementById("status-message");

    let sessionId = null;
    let selectedFile = null;
    let pollTimer = null;

    const PIPELINE_LABELS = {
        uploaded: "Uploading...",
        profiling: "Profiling...",
        cleaning: "Cleaning data...",
        eda: "Running EDA...",
        preprocessing: "Preprocessing...",
        training: "Training models...",
        evaluating: "Evaluating models...",
        explaining: "Generating AI insights...",
        completed: "Completed.",
        failed: "Failed.",
    };

    function setStatus(msg, isError = false) {
        statusMessage.textContent = msg;
        statusMessage.classList.toggle("error", isError);
    }

    function updateStartButtonState() {
        const hasFile = !!sessionId;
        const hasKey = groqKeyInput.value.trim().length > 0;
        const hasTarget = !!targetSelect.value;
        startBtn.disabled = !(hasFile && hasKey && hasTarget);
    }

    async function uploadFile(file) {
        const form = new FormData();
        form.append("file", file);

        setStatus("Uploading file...");
        const resp = await fetch("/api/upload", { method: "POST", body: form });
        const data = await resp.json();

        if (!resp.ok || !data.success) {
            setStatus(data.error || "Upload failed.", true);
            return;
        }

        sessionId = data.session_id;
        fileStatus.style.color = "var(--success)";
        fileStatus.textContent = `Uploaded: ${data.original_filename} (${data.n_columns} columns)`;

        targetSelect.innerHTML = "";
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Select the column to predict";
        targetSelect.appendChild(placeholder);

        data.columns.forEach((col) => {
            const opt = document.createElement("option");
            opt.value = col;
            opt.textContent = col;
            targetSelect.appendChild(opt);
        });
        targetSelect.disabled = false;

        setStatus("");
        updateStartButtonState();
    }

    function handleFileSelected(file) {
        if (!file) return;
        if (!file.name.toLowerCase().endsWith(".csv")) {
            fileStatus.style.color = "var(--danger)";
            fileStatus.textContent = "Please select a .csv file.";
            return;
        }
        selectedFile = file;
        fileStatus.style.color = "var(--text-muted)";
        fileStatus.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB) — uploading...`;
        uploadFile(file);
    }

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        handleFileSelected(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", (e) => handleFileSelected(e.target.files[0]));

    groqKeyInput.addEventListener("input", updateStartButtonState);
    targetSelect.addEventListener("change", updateStartButtonState);

    async function pollStatus() {
        const resp = await fetch(`/api/status/${sessionId}`);
        const data = await resp.json();

        if (!data.success) {
            setStatus(data.error || "Status check failed.", true);
            clearInterval(pollTimer);
            return;
        }

        const label = PIPELINE_LABELS[data.stage] || data.stage;
        setStatus(`${label} (${data.progress}%)`);

        if (data.stage === "completed") {
            clearInterval(pollTimer);
            setStatus("Analysis complete! Opening dashboard...");
            const dashResp = await fetch(`/api/dashboard/${sessionId}`);
            const dashData = await dashResp.json();
            if (dashData.success) {
                window.open(dashData.dashboard_url, "_blank");
                setStatus(`Analysis complete. Dashboard opened in a new tab. Session: ${sessionId}`);
            }
        } else if (data.stage === "failed") {
            clearInterval(pollTimer);
            setStatus(`Analysis failed: ${data.error || "unknown error"}`, true);
        }
    }

    startBtn.addEventListener("click", async () => {
        if (!sessionId || !targetSelect.value) return;

        startBtn.disabled = true;
        setStatus("Starting AI analysis...");

        const resp = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: sessionId,
                target_column: targetSelect.value,
                groq_api_key: groqKeyInput.value.trim(),
            }),
        });
        const data = await resp.json();

        if (!resp.ok || !data.success) {
            setStatus(data.error || "Failed to start analysis.", true);
            startBtn.disabled = false;
            return;
        }

        pollTimer = setInterval(pollStatus, 1500);
    });
})();
