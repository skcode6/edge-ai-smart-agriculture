/**
 * Edge AI Smart Agriculture Farmer Dashboard
 * Client-side JavaScript Handler
 */

document.addEventListener('DOMContentLoaded', () => {
    // ----------------------------------------------------------------------
    // 1. DOM Element References
    // ----------------------------------------------------------------------
    // Navigation Links
    const navLinks = document.querySelectorAll('.nav-link');

    // Section 2: Crop Disease Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const dropPrompt = document.getElementById('drop-prompt');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const removeImgBtn = document.getElementById('remove-img-btn');
    const fileNameText = document.getElementById('file-name-text');
    const fileSizeText = document.getElementById('file-size-text');
    const analyzeBtn = document.getElementById('analyze-btn');

    // Disease Results Elements
    const diseaseEmptyState = document.getElementById('disease-empty-state');
    const diseaseOutputBox = document.getElementById('disease-output-box');
    const diseaseStatusBanner = document.getElementById('disease-status-banner');
    const diseaseIconHolder = document.getElementById('disease-icon-holder');
    const diseaseStatusTag = document.getElementById('disease-status-tag');
    const diseaseTitle = document.getElementById('disease-title');
    const diseaseConfidence = document.getElementById('disease-confidence');
    const diseaseDescription = document.getElementById('disease-description');
    const diseaseRecommendation = document.getElementById('disease-recommendation');

    // Section 3: Environmental Stress Elements
    const stressForm = document.getElementById('stress-form');
    const tempInput = document.getElementById('temp-input');
    const humidityInput = document.getElementById('humidity-input');
    const moistureInput = document.getElementById('moisture-input');
    const lightInput = document.getElementById('light-input');
    const evaluateBtn = document.getElementById('evaluate-btn');

    // Stress Results Elements
    const stressEmptyState = document.getElementById('stress-empty-state');
    const stressOutputBox = document.getElementById('stress-output-box');
    const stressAlertBanner = document.getElementById('stress-alert-banner');
    const stressClassBadge = document.getElementById('stress-class-badge');
    const stressLabelText = document.getElementById('stress-label-text');
    const stressSummaryText = document.getElementById('stress-summary-text');
    const stressActionText = document.getElementById('stress-action-text');

    let currentSelectedFile = null;

    // ----------------------------------------------------------------------
    // 2. Navigation Active State Handling
    // ----------------------------------------------------------------------
    window.addEventListener('scroll', () => {
        let currentSection = '';
        const sections = document.querySelectorAll('section');
        sections.forEach(section => {
            const sectionTop = section.offsetTop - 120;
            if (window.scrollY >= sectionTop) {
                currentSection = section.getAttribute('id');
            }
        });

        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${currentSection}`) {
                link.classList.add('active');
            }
        });
    });

    // ----------------------------------------------------------------------
    // 3. Drag and Drop & Image Upload Logic
    // ----------------------------------------------------------------------
    // Trigger file selection via browse button
    if (browseBtn) {
        browseBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            fileInput.click();
        });
    }

    if (dropZone) {
        dropZone.addEventListener('click', () => {
            if (!currentSelectedFile) {
                fileInput.click();
            }
        });

        // Dragover effect
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });

        // Drop event
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleFileSelection(e.dataTransfer.files[0]);
            }
        });
    }

    // File input change
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleFileSelection(e.target.files[0]);
            }
        });
    }

    // Handle File Preview Display
    function handleFileSelection(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file (JPEG, PNG, WEBP).');
            return;
        }

        currentSelectedFile = file;

        // Render preview image
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropPrompt.classList.add('hidden');
            previewContainer.classList.remove('hidden');
            
            fileNameText.textContent = file.name;
            fileSizeText.textContent = formatBytes(file.size);
            
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // Remove selected image
    if (removeImgBtn) {
        removeImgBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            resetImageUpload();
        });
    }

    function resetImageUpload() {
        currentSelectedFile = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        dropPrompt.classList.remove('hidden');
        analyzeBtn.disabled = true;

        // Reset result card view
        diseaseOutputBox.classList.add('hidden');
        diseaseEmptyState.classList.remove('hidden');
    }

    function formatBytes(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    // ----------------------------------------------------------------------
    // 4. API Endpoint 1: Crop Disease Detection Call (/api/predict_disease)
    // ----------------------------------------------------------------------
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', async () => {
            if (!currentSelectedFile) return;

            // UI Loading State
            setButtonLoading(analyzeBtn, true, 'Analyzing Leaf...');

            const formData = new FormData();
            formData.append('file', currentSelectedFile);

            try {
                const response = await fetch('/api/predict_disease', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (response.ok && result.status === 'success') {
                    renderDiseaseResult(result);
                } else {
                    alert(`Error: ${result.message || 'Failed to analyze crop image.'}`);
                }
            } catch (error) {
                console.error('Error calling /api/predict_disease:', error);
                alert('Server connection error. Make sure app.py is running on http://127.0.0.1:5000');
            } finally {
                setButtonLoading(analyzeBtn, false, 'Analyze Crop Health');
            }
        });
    }

    function renderDiseaseResult(data) {
        diseaseEmptyState.classList.add('hidden');
        diseaseOutputBox.classList.remove('hidden');

        diseaseTitle.textContent = `${data.plant} - ${data.condition}`;
        diseaseConfidence.textContent = `${data.confidence}% Confidence`;
        diseaseDescription.textContent = data.description;
        diseaseRecommendation.textContent = data.recommendation;

        if (data.is_healthy) {
            diseaseStatusBanner.className = 'status-banner banner-healthy';
            diseaseStatusTag.textContent = 'Healthy Crop';
            diseaseIconHolder.innerHTML = `
                <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.5">
                    <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
            `;
        } else {
            diseaseStatusBanner.className = 'status-banner banner-diseased';
            diseaseStatusTag.textContent = 'Disease Detected';
            diseaseIconHolder.innerHTML = `
                <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.5">
                    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                    <line x1="12" y1="9" x2="12" y2="13"></line>
                    <line x1="12" y1="17" x2="12.01" y2="17"></line>
                </svg>
            `;
        }
    }

    // ----------------------------------------------------------------------
    // 5. API Endpoint 2: Environmental Stress Call (/api/predict_stress)
    // ----------------------------------------------------------------------
    if (stressForm) {
        stressForm.addEventListener('submit', async (e) => {
            e.preventDefault();

            const temp = parseFloat(tempInput.value);
            const humidity = parseFloat(humidityInput.value);
            const moisture = parseFloat(moistureInput.value);
            const light = parseFloat(lightInput.value);

            if (isNaN(temp) || isNaN(humidity) || isNaN(moisture) || isNaN(light)) {
                alert('Please enter valid numeric values for all sensor parameters.');
                return;
            }

            // UI Loading State
            setButtonLoading(evaluateBtn, true, 'Evaluating Sensors...');

            const payload = {
                temperature: temp,
                humidity: humidity,
                soil_moisture: moisture,
                light_intensity: light
            };

            try {
                const response = await fetch('/api/predict_stress', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(payload)
                });

                const result = await response.json();

                if (response.ok && result.status === 'success') {
                    renderStressResult(result);
                } else {
                    alert(`Error: ${result.message || 'Failed to evaluate environmental stress.'}`);
                }
            } catch (error) {
                console.error('Error calling /api/predict_stress:', error);
                alert('Server connection error. Make sure app.py is running on http://127.0.0.1:5000');
            } finally {
                setButtonLoading(evaluateBtn, false, 'Evaluate Conditions');
            }
        });
    }

    function renderStressResult(data) {
        stressEmptyState.classList.add('hidden');
        stressOutputBox.classList.remove('hidden');

        stressClassBadge.textContent = `Class ${data.stress_class}`;
        stressLabelText.textContent = data.stress_label;
        stressSummaryText.textContent = data.summary;
        stressActionText.textContent = data.action;

        // Apply color badge alert classes
        stressAlertBanner.className = 'alert-banner';
        if (data.stress_class === 0) {
            stressAlertBanner.classList.add('alert-green');
        } else if (data.stress_class === 1) {
            stressAlertBanner.classList.add('alert-orange');
        } else if (data.stress_class === 2) {
            stressAlertBanner.classList.add('alert-red');
        } else {
            stressAlertBanner.classList.add('alert-green');
        }
    }

    // ----------------------------------------------------------------------
    // 6. Utility Functions
    // ----------------------------------------------------------------------
    function setButtonLoading(btn, isLoading, loadingText) {
        const textSpan = btn.querySelector('.btn-text');
        const spinnerSpan = btn.querySelector('.btn-spinner');

        if (isLoading) {
            btn.disabled = true;
            if (textSpan) textSpan.classList.add('hidden');
            if (spinnerSpan) spinnerSpan.classList.remove('hidden');
        } else {
            btn.disabled = false;
            if (textSpan) textSpan.classList.remove('hidden');
            if (spinnerSpan) spinnerSpan.classList.add('hidden');
        }
    }
});

/**
 * Global function to load telemetry presets into the form
 */
window.loadPreset = function(type) {
    const tempInput = document.getElementById('temp-input');
    const humidityInput = document.getElementById('humidity-input');
    const moistureInput = document.getElementById('moisture-input');
    const lightInput = document.getElementById('light-input');

    if (type === 'normal') {
        tempInput.value = 26.5;
        humidityInput.value = 65.0;
        moistureInput.value = 55.0;
        lightInput.value = 32000;
    } else if (type === 'dry') {
        tempInput.value = 30.0;
        humidityInput.value = 45.0;
        moistureInput.value = 25.0;
        lightInput.value = 42000;
    } else if (type === 'extreme') {
        tempInput.value = 38.5;
        humidityInput.value = 22.0;
        moistureInput.value = 18.0;
        lightInput.value = 58000;
    }
};
