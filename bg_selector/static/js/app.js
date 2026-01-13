document.addEventListener('DOMContentLoaded', () => {
    console.log("BG Selector App loaded");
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
            if (!Array.isArray(csvData)) {
                console.error("CSV Data is not an array:", csvData);
                csvData = [];
                throw new Error("Invalid CSV data format received");
            }
            buildEditOrder();
            currentEditIndex = 0;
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
        // Do not reset currentEditIndex here
    }

    function addNewRow() {
        let newId = 1;
        let newSide = 'right';

        if (csvData.length > 0) {
            const lastRow = csvData[csvData.length - 1];
            newId = parseInt(lastRow.id) + 1;
            newSide = lastRow.side;
        }

        csvData.push({
            id: newId,
            side: newSide,
            y_start: 0,
            y_stop: 0
        });

        const oldLength = editOrder.length;
        buildEditOrder();
        // Point to the first field of the new row (y_start)
        // Which is at the index that used to be 'length' (0-indexed append)
        currentEditIndex = oldLength;
    }

    function handleValueUpdate(scanValue) {
        if (currentEditIndex < 0 || currentEditIndex >= editOrder.length) return;

        const target = editOrder[currentEditIndex];
        csvData[target.rowIdx][target.field] = scanValue;

        if (currentEditIndex < editOrder.length - 1) {
            currentEditIndex++;
        } else {
            // End of list, auto-add row
            addNewRow();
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

    function renderTable() {
        csvTableBody.innerHTML = '';
        csvData.forEach((row, rowIndex) => {
            const tr = document.createElement('tr');

            // Determine if this is the active row based on currentEditIndex
            let isActiveRow = false;
            let activeField = null;

            if (currentEditIndex >= 0 && currentEditIndex < editOrder.length) {
                const target = editOrder[currentEditIndex];
                if (target.rowIdx === rowIndex) {
                    isActiveRow = true;
                    activeField = target.field;
                    tr.classList.add('active-row');
                }
            }

            // ID
            const tdId = document.createElement('td');
            tdId.textContent = row.id;
            tr.appendChild(tdId);

            // y_start
            const tdStart = document.createElement('td');
            tdStart.textContent = row.y_start;
            if (isActiveRow && activeField === 'y_start') {
                tdStart.classList.add('active-cell');
            }
            tdStart.onclick = () => {
                // Find index for this cell
                const idx = editOrder.findIndex(item => item.rowIdx === rowIndex && item.field === 'y_start');
                if (idx !== -1) {
                    currentEditIndex = idx;
                    renderTable();
                }
            };
            tr.appendChild(tdStart);

            // y_stop
            const tdStop = document.createElement('td');
            tdStop.textContent = row.y_stop;
            if (isActiveRow && activeField === 'y_stop') {
                tdStop.classList.add('active-cell');
            }
            tdStop.onclick = () => {
                const idx = editOrder.findIndex(item => item.rowIdx === rowIndex && item.field === 'y_stop');
                if (idx !== -1) {
                    currentEditIndex = idx;
                    renderTable();
                }
            };
            tr.appendChild(tdStop);

            // side
            const tdSide = document.createElement('td');
            tdSide.textContent = row.side;
            tr.appendChild(tdSide);

            csvTableBody.appendChild(tr);
        });

        // Scroll active row into view
        const activeEl = csvTableBody.querySelector('.active-row');
        if (activeEl) {
            activeEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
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

    const addRowBtn = document.getElementById('addRowBtn');
    if (addRowBtn) {
        addRowBtn.addEventListener('click', () => {
            addNewRow();
            saveCSV();
            renderTable();
        });
    }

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
            ctx.strokeStyle = 'rgba(255, 255, 0, 0.8)'; // Yellow cursor
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        // Draw Active Row's Band
        if (currentEditIndex >= 0 && currentEditIndex < editOrder.length) {
            const targetRowIdx = editOrder[currentEditIndex].rowIdx;
            const row = csvData[targetRowIdx];

            if (row && currentMetadata) {
                // We need both y_start and y_stop to draw a band? 
                // Or if we only have one, draw a line?

                // Helper to convert Scan to User Pixel Y (Display coordination)
                // scan = img_y_start + (H - py) => py = H - (scan - img_y_start)
                const toPixelY = (scan) => {
                    return CANVAS_HEIGHT - (scan - currentMetadata.y_start);
                };

                const pStart = toPixelY(row.y_start);
                const pStop = toPixelY(row.y_stop);

                // Draw Start Line (Red)
                if (row.y_start > 0) {
                    ctx.beginPath();
                    ctx.moveTo(0, pStart);
                    ctx.lineTo(canvas.width, pStart);
                    ctx.strokeStyle = 'red';
                    ctx.lineWidth = 2;
                    ctx.stroke();
                    ctx.fillStyle = 'red';
                    ctx.font = "16px Arial";
                    ctx.fillText("Top", 10, pStart - 5);
                }

                // Draw Stop Line (Blue)
                if (row.y_stop > 0) {
                    ctx.beginPath();
                    ctx.moveTo(0, pStop);
                    ctx.lineTo(canvas.width, pStop);
                    ctx.strokeStyle = 'cyan';
                    ctx.lineWidth = 2;
                    ctx.stroke();
                    ctx.fillStyle = 'cyan';
                    ctx.fillText("Bottom", 10, pStop + 20);
                }

                // Draw Band if both exist
                if (row.y_start > 0 && row.y_stop > 0) {
                    const topY = Math.min(pStart, pStop); // Visual top (smaller pixel val)
                    const height = Math.abs(pStart - pStop);

                    ctx.fillStyle = 'rgba(0, 255, 0, 0.2)'; // Green band
                    ctx.fillRect(0, topY, canvas.width, height);
                }
            }
        }
    }

    // Init
    fetchDatasets(); // This calls loadAllData() internally
});
