document.addEventListener('DOMContentLoaded', () => {
    console.log("App.js v2 loaded - Auto-row generation enabled");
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
    let availableImages = []; // List of all images for current dataset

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
            // We only want to edit Left (x_min) and Right (x_max)
            // y_start and y_stop are fixed references
            editOrder.push({ rowIdx: idx, field: 'x_min' });
            editOrder.push({ rowIdx: idx, field: 'x_max' });
        });
    }

    // addNewRow removed as rows are fixed from y1_list

    function handleValueUpdate(scanValue) {
        if (currentEditIndex < 0 || currentEditIndex >= editOrder.length) return;

        const target = editOrder[currentEditIndex];
        csvData[target.rowIdx][target.field] = scanValue;

        if (currentEditIndex < editOrder.length - 1) {
            currentEditIndex++;
        } else {
            // Cycle back to 0 or stay at end? Let's stay at end.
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

    function jumpToRow(row) {
        // Find which image contains this row's y_start
        // Condition: img.y_start <= row.y_start < img.y_start + CANVAS_HEIGHT
        // Actually, since there might be overlap or gaps, we just need to find the best fit.
        // We look for the image where the row is visible. 

        // y_start in CSV is absolute scan line.
        // Image covers [img.y_start, img.y_start + CANVAS_HEIGHT] relatively (inverted on screen)
        // Actually, scan = y_start + (CANVAS_HEIGHT - pixelY)
        // Max scan = img.y_start + CANVAS_HEIGHT (at pixelY=0)
        // Min scan = img.y_start + 0 (at pixelY=CANVAS_HEIGHT)
        // So row.y_start must be between [img.y_start, img.y_start + CANVAS_HEIGHT]

        const targetScan = row.y_start;
        const foundImg = availableImages.find(img => {
            return targetScan >= img.y_start && targetScan <= img.y_start + CANVAS_HEIGHT;
        });

        if (foundImg) {
            // If we are already on this image, do nothing
            if (currentMetadata && currentMetadata.filename === foundImg.filename) {
                return;
            }

            // Update select box
            // We need to match the value stringified
            // This is a bit inefficient, but safe
            for (let i = 0; i < imageSelect.options.length; i++) {
                const optVal = JSON.parse(imageSelect.options[i].value);
                if (optVal.filename === foundImg.filename) {
                    imageSelect.selectedIndex = i;
                    break;
                }
            }

            loadImage(foundImg);
        } else {
            console.warn("No image found for scan line:", targetScan);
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

            // y_start (Read-only)
            const tdYStart = document.createElement('td');
            tdYStart.textContent = row.y_start;
            tr.appendChild(tdYStart);

            // y_stop (Read-only)
            const tdYStop = document.createElement('td');
            tdYStop.textContent = row.y_stop;
            tr.appendChild(tdYStop);

            // x_min (Left) - Editable
            const tdXMin = document.createElement('td');
            tdXMin.textContent = row.x_min;
            if (isActiveRow && activeField === 'x_min') {
                tdXMin.classList.add('active-cell');
            }
            tdXMin.onclick = () => {
                const idx = editOrder.findIndex(item => item.rowIdx === rowIndex && item.field === 'x_min');
                if (idx !== -1) {
                    currentEditIndex = idx;
                    renderTable();
                    jumpToRow(row); // Auto-navigate
                    draw(); // Redraw lines
                }
            };
            tr.appendChild(tdXMin);

            // x_max (Right) - Editable
            const tdXMax = document.createElement('td');
            tdXMax.textContent = row.x_max;
            if (isActiveRow && activeField === 'x_max') {
                tdXMax.classList.add('active-cell');
            }
            tdXMax.onclick = () => {
                const idx = editOrder.findIndex(item => item.rowIdx === rowIndex && item.field === 'x_max');
                if (idx !== -1) {
                    currentEditIndex = idx;
                    renderTable();
                    jumpToRow(row); // Auto-navigate
                    draw(); // Redraw lines
                }
            };
            tr.appendChild(tdXMax);

            csvTableBody.appendChild(tr);
        });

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
            availableImages = images; // Store globally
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

    // Add Row button removed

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
        const scan = y_start + (CANVAS_HEIGHT - pixelY); // Assuming 1px = 1 unit
        return Math.floor(scan);
    }

    let mouseX = -1;
    let mouseY = -1;

    canvas.addEventListener('mousemove', (e) => {
        const pos = getMousePos(e);
        mouseX = pos.x;
        mouseY = pos.y;

        // Show Coordinates
        const scan = calculateScanIndex(mouseY);
        hoverInfo.textContent = `X: ${Math.floor(mouseX)}, Scan: ${scan}`;

        draw();
    });

    canvas.addEventListener('mouseleave', () => {
        mouseX = -1;
        mouseY = -1;
        draw();
    });

    canvas.addEventListener('click', (e) => {
        const pos = getMousePos(e);
        // We act on Click X
        handleValueUpdate(Math.floor(pos.x));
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

        // 1. Draw Active Row's Horizontal Bounds (Red)
        if (currentEditIndex >= 0 && currentEditIndex < editOrder.length) {
            const targetRowIdx = editOrder[currentEditIndex].rowIdx;
            const row = csvData[targetRowIdx];

            if (row && currentMetadata) {
                // Convert Scan Y to Pixel Y
                // Scan = y_start + (H - py)  => py = H - (Scan - y_start)
                const imgYStart = currentMetadata.y_start;

                const pY_Start = CANVAS_HEIGHT - (row.y_start - imgYStart);
                const pY_Stop = CANVAS_HEIGHT - (row.y_stop - imgYStart);

                ctx.beginPath();
                ctx.strokeStyle = 'rgba(255, 0, 0, 0.8)';
                ctx.lineWidth = 2;

                // Line for Start
                ctx.moveTo(0, pY_Start);
                ctx.lineTo(CANVAS_WIDTH, pY_Start);

                // Line for Stop
                ctx.moveTo(0, pY_Stop);
                ctx.lineTo(CANVAS_WIDTH, pY_Stop);
                ctx.stroke();

                // Fill the band slightly
                ctx.fillStyle = 'rgba(255, 0, 0, 0.1)';
                ctx.fillRect(0, pY_Stop, CANVAS_WIDTH, pY_Start - pY_Stop);

                // 2. Draw Vertical Bounds if they exist
                if (row.x_min > 0) {
                    ctx.beginPath();
                    ctx.strokeStyle = '#00ff00'; // Green for Left
                    ctx.lineWidth = 2;
                    ctx.moveTo(row.x_min, 0);
                    ctx.lineTo(row.x_min, CANVAS_HEIGHT);
                    ctx.stroke();
                }

                if (row.x_max > 0) {
                    ctx.beginPath();
                    ctx.strokeStyle = '#0000ff'; // Blue for Right
                    ctx.lineWidth = 2;
                    ctx.moveTo(row.x_max, 0);
                    ctx.lineTo(row.x_max, CANVAS_HEIGHT);
                    ctx.stroke();
                }
            }
        }

        // Mouse Cursor Line (Vertical)
        if (mouseX >= 0) {
            ctx.beginPath();
            ctx.moveTo(mouseX, 0);
            ctx.lineTo(mouseX, CANVAS_HEIGHT);
            ctx.strokeStyle = 'yellow';
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    }

    // Init
    fetchDatasets(); // This calls loadAllData() internally
});
