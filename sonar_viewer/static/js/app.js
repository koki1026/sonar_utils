document.addEventListener('DOMContentLoaded', () => {
    const datasetSelect = document.getElementById('datasetSelect');
    const imageSelect = document.getElementById('imageSelect');
    const refreshBtn = document.getElementById('refreshBtn');
    const canvas = document.getElementById('sonarCanvas');
    const ctx = canvas.getContext('2d');
    const hoverInfo = document.getElementById('hoverInfo');
    const clickInfo = document.getElementById('clickInfo');

    // CSV UI Elements
    const csvTableBody = document.querySelector('#csvTable tbody');
    const csvStatus = document.getElementById('csvStatus');

    let currentImage = null; // Image Object
    let currentMetadata = null; // { y_start, filename, ... }

    // CSV Data State
    let csvData = []; // Array of objects
    let editOrder = [];
    let currentEditIndex = 0;

    const CANVAS_HEIGHT = 1280;
    const CANVAS_WIDTH = 2560;

    // --- Dataset Logic ---
    async function fetchDatasets() {
        try {
            const res = await fetch('/api/datasets');
            const datasets = await res.json();

            datasetSelect.innerHTML = '';
            datasets.forEach(ds => {
                const option = document.createElement('option');
                option.value = ds;
                option.textContent = ds;
                if (ds === 'gidai3-3') option.selected = true; // Default
                datasetSelect.appendChild(option);
            });

            // Initial Load
            loadAllData();

        } catch (e) {
            console.error("Error fetching datasets:", e);
        }
    }

    datasetSelect.addEventListener('change', () => {
        loadAllData();
    });

    function getSelectedDataset() {
        return datasetSelect.value || 'gidai3-3';
    }

    function loadAllData() {
        fetchCSV();
        fetchImages();
    }

    // --- CSV Logic ---
    async function fetchCSV() {
        const ds = getSelectedDataset();
        try {
            csvStatus.textContent = "Loading CSV...";
            const res = await fetch(`/api/csv?dataset=${ds}`);
            if (!res.ok) throw new Error("Failed to load CSV");
            csvData = await res.json();
            buildEditOrder();
            renderTable();
            csvStatus.textContent = "CSV Loaded";
        } catch (e) {
            console.error(e);
            csvStatus.textContent = "Error: " + e.message;
            // Clear table on error
            csvData = [];
            renderTable();
        }
    }

    async function saveCSV() {
        const ds = getSelectedDataset();
        try {
            csvStatus.textContent = "Saving...";
            const res = await fetch(`/api/csv?dataset=${ds}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(csvData)
            });
            if (!res.ok) throw new Error("Failed to save");
            csvStatus.textContent = "Saved";
        } catch (e) {
            console.error(e);
            csvStatus.textContent = "Error saving: " + e;
        }
    }

    function buildEditOrder() {
        editOrder = [];
        csvData.forEach((row, idx) => {
            editOrder.push({ rowIdx: idx, field: 'y_start' });
            editOrder.push({ rowIdx: idx, field: 'y_stop' });
        });
        currentEditIndex = 0;
    }

    function renderTable() {
        csvTableBody.innerHTML = '';
        csvData.forEach((row, idx) => {
            const tr = document.createElement('tr');

            // ID
            const tdId = document.createElement('td');
            tdId.textContent = row.id;
            tr.appendChild(tdId);

            // Start
            const tdStart = document.createElement('td');
            tdStart.textContent = row.y_start !== null ? row.y_start : '';
            if (isCurrentEdit(idx, 'y_start')) {
                tdStart.classList.add('active-cell');
                tr.classList.add('active-row');
                tdStart.scrollIntoView({ behavior: "smooth", block: "center" });
            }
            tdStart.onclick = () => setEditIndex(idx, 'y_start');
            tr.appendChild(tdStart);

            // Stop
            const tdStop = document.createElement('td');
            tdStop.textContent = row.y_stop !== null ? row.y_stop : '';
            if (isCurrentEdit(idx, 'y_stop')) {
                tdStop.classList.add('active-cell');
                if (!tr.classList.contains('active-row')) tr.classList.add('active-row');
            }
            tdStop.onclick = () => setEditIndex(idx, 'y_stop');
            tr.appendChild(tdStop);

            // Side
            const tdSide = document.createElement('td');
            tdSide.textContent = row.side;
            tr.appendChild(tdSide);

            csvTableBody.appendChild(tr);
        });
    }

    function isCurrentEdit(rowIdx, field) {
        if (currentEditIndex < 0 || currentEditIndex >= editOrder.length) return false;
        const target = editOrder[currentEditIndex];
        return target.rowIdx === rowIdx && target.field === field;
    }

    function setEditIndex(rowIdx, field) {
        const found = editOrder.findIndex(x => x.rowIdx === rowIdx && x.field === field);
        if (found !== -1) {
            currentEditIndex = found;
            renderTable();
        }
    }

    function handleValueUpdate(scanValue) {
        if (currentEditIndex < 0 || currentEditIndex >= editOrder.length) return;

        const target = editOrder[currentEditIndex];
        csvData[target.rowIdx][target.field] = scanValue;

        if (currentEditIndex < editOrder.length - 1) {
            currentEditIndex++;
        }

        saveCSV();
        renderTable();
    }

    function navigateBack() {
        if (currentEditIndex > 0) {
            currentEditIndex--;
            renderTable();
        }
    }

    // --- Image Logic ---

    async function fetchImages() {
        const ds = getSelectedDataset();
        try {
            const response = await fetch(`/api/images?dataset=${ds}`);
            const images = await response.json();

            imageSelect.innerHTML = '';
            images.forEach(img => {
                const option = document.createElement('option');
                option.value = JSON.stringify(img);
                option.textContent = `Chunk ${img.y_start} (${img.filename})`;
                imageSelect.appendChild(option);
            });

            if (images.length > 0) {
                loadImage(images[0]);
            } else {
                // Clear canvas if no images
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                currentImage = null;
            }
        } catch (e) {
            console.error("Error fetching images:", e);
        }
    }

    function loadImage(metadata) {
        currentMetadata = metadata;
        currentImage = new Image();
        currentImage.onload = () => {
            canvas.width = currentImage.width;
            canvas.height = currentImage.height;
            draw();
        };
        currentImage.src = metadata.path;
    }

    imageSelect.addEventListener('change', (e) => {
        const metadata = JSON.parse(e.target.value);
        loadImage(metadata);
    });

    refreshBtn.addEventListener('click', () => {
        loadAllData();
    });

    // Interactive Logic
    function getMousePos(evt) {
        const rect = canvas.getBoundingClientRect();
        const x = (evt.clientX - rect.left) * (canvas.width / rect.width);
        const y = (evt.clientY - rect.top) * (canvas.height / rect.height);
        return { x, y };
    }

    function calculateScanIndex(pixelY) {
        if (!currentMetadata) return 0;

        const y_start = currentMetadata.y_start;
        const px_per_scan = 1.0;
        const rel_s = (CANVAS_HEIGHT - pixelY) / px_per_scan;
        const scan = y_start + rel_s;
        return Math.floor(scan);
    }

    let mouseY = -1;

    canvas.addEventListener('mousemove', (e) => {
        const pos = getMousePos(e);
        mouseY = pos.y;

        const scan = calculateScanIndex(mouseY);
        hoverInfo.textContent = `Hover Scan: ${scan}`;

        draw();
    });

    canvas.addEventListener('mouseleave', () => {
        mouseY = -1;
        draw();
    });

    canvas.addEventListener('click', (e) => {
        const pos = getMousePos(e);
        const scan = calculateScanIndex(pos.y);
        clickInfo.textContent = `Clicked Scan: ${scan}`;
        clickInfo.style.color = '#4fc1ff';

        handleValueUpdate(scan);
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Backspace') {
            navigateBack();
            e.preventDefault();
        }
    });

    function draw() {
        if (!currentImage) return;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(currentImage, 0, 0);

        if (mouseY >= 0 && mouseY <= canvas.height) {
            ctx.beginPath();
            ctx.moveTo(0, mouseY);
            ctx.lineTo(canvas.width, mouseY);
            ctx.strokeStyle = 'red';
            ctx.lineWidth = 2;
            ctx.stroke();
        }
    }

    // Init
    fetchDatasets(); // This calls loadAllData() internally
});
