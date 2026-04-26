const API_BASE = 'http://localhost:5000/api';
let updateInterval = null;
let detectionsMap = new Map();

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkStatus();
    startUpdates();
    updateEmployees();
    
    document.getElementById('clearAlerts').addEventListener('click', clearAlerts);
    
    const gridSelect = document.getElementById('gridSelect');
    if (gridSelect) {
        gridSelect.addEventListener('change', (e) => {
            updateGrid(parseInt(e.target.value));
        });
    }
    updateGrid(1); // init grid
    
    // Initialize camera button
    const initBtn = document.getElementById('initCameraBtn');
    if (initBtn) {
        initBtn.addEventListener('click', async () => {
            initBtn.disabled = true;
            initBtn.textContent = 'Initializing...';
            const success = await initCamera();
            initBtn.disabled = false;
            initBtn.textContent = 'Initialize Camera';
            if (success) {
                setTimeout(() => {
                    updateDetections();
                }, 500);
            }
        });
    }
    
    // Try to initialize camera on page load
    setTimeout(() => {
        initCamera();
    }, 500);
});

async function checkStatus() {
    try {
        const response = await fetch(`${API_BASE}/status`);
        const data = await response.json();
        
        updateStatusIndicator(true);
        document.getElementById('knownFacesCount').textContent = data.known_faces_count || 0;
    } catch (error) {
        console.error('Status check failed:', error);
        updateStatusIndicator(false);
    }
}

function updateStatusIndicator(connected) {
    const dot = document.getElementById('statusDot');
    const text = document.getElementById('statusText');
    
    if (connected) {
        dot.classList.add('connected');
        text.textContent = 'Connected';
    } else {
        dot.classList.remove('connected');
        text.textContent = 'Disconnected';
    }
}

async function startUpdates() {
    // Update detections every 100ms (10 FPS)
    updateInterval = setInterval(async () => {
        await updateDetections();
    }, 100);
    
    // Update alerts every 2 seconds
    setInterval(async () => {
        await updateAlerts();
    }, 2000);
    
    // Check status every 5 seconds
    setInterval(checkStatus, 5000);
}

let cameraErrorShown = false;

async function initCamera() {
    try {
        const response = await fetch(`${API_BASE}/camera/init`, { method: 'POST' });
        const data = await response.json();
        
        if (data.success) {
            cameraErrorShown = false;
            showCameraMessage('Camera initialized successfully!', 'success');
            return true;
        } else {
            showCameraMessage(data.message || 'Failed to initialize camera', 'error');
            return false;
        }
    } catch (error) {
        showCameraMessage('Failed to connect to server', 'error');
        return false;
    }
}

function showCameraMessage(message, type) {
    const noFeeds = document.querySelectorAll('.noFeedText');
    noFeeds.forEach(nf => {
        nf.textContent = message;
        nf.className = `noFeedText ${type}`;
        nf.classList.remove('hidden');
    });
}

async function updateDetections() {
    try {
        const response = await fetch(`${API_BASE}/detections`);
        
        if (!response.ok && response.status === 503) {
            const data = await response.json();
            if (data.error && !cameraErrorShown) {
                showCameraMessage(data.error, 'error');
                cameraErrorShown = true;
                
                if (!cameraErrorShown) {
                    showCameraMessage(data.error, 'error');
                    cameraErrorShown = true;
                }
            }
            return;
        }
        
        const data = await response.json();
        
        if (data.error) {
            console.error('Detection error:', data.error);
            if (!cameraErrorShown) {
                showCameraMessage(data.error, 'error');
                cameraErrorShown = true;
            }
            return;
        }
        
        cameraErrorShown = false;
        
        // Update video feed
        if (data.frame) {
            const videoFeeds = document.querySelectorAll('.videoFeed');
            videoFeeds.forEach(img => { img.src = data.frame; img.classList.add('active'); });
            const noFeeds = document.querySelectorAll('.noFeedText');
            noFeeds.forEach(el => el.classList.add('hidden'));
        } else {
            const videoFeeds = document.querySelectorAll('.videoFeed');
            videoFeeds.forEach(img => img.classList.remove('active'));
            const noFeeds = document.querySelectorAll('.noFeedText');
            noFeeds.forEach(el => {
                el.classList.remove('hidden');
                if (!cameraErrorShown) el.textContent = 'Waiting for camera feed...';
            });
        }
        
        // Update detections
        updateDetectionsList(data.detections || []);
        document.getElementById('activeDetections').textContent = data.detections?.length || 0;
        
    } catch (error) {
        console.error('Failed to fetch detections:', error);
        updateStatusIndicator(false);
        if (!cameraErrorShown) {
            showCameraMessage('Connection error. Please check if server is running.', 'error');
            cameraErrorShown = true;
        }
    }
}

function updateDetectionsList(detections) {
    const container = document.getElementById('detectionsList');
    
    if (detections.length === 0) {
        container.innerHTML = '<div class="no-detections">No detections</div>';
        detectionsMap.clear();
        return;
    }
    
    // Update detections map
    detections.forEach(det => {
        detectionsMap.set(det.track_id, det);
    });
    
    // Remove old detections (not seen in current frame)
    const currentIds = new Set(detections.map(d => d.track_id));
    for (const [id] of detectionsMap) {
        if (!currentIds.has(id)) {
            detectionsMap.delete(id);
        }
    }
    
    // Render detections
    container.innerHTML = Array.from(detectionsMap.values())
        .map(det => createDetectionCard(det))
        .join('');
}

function createDetectionCard(detection) {
    const statusClass = detection.status === 'Unknown' ? 'unknown' : '';
    const alertClass = detection.alert ? 'alert' : '';
    const genderIcon = detection.gender === 'Male' ? '♂' : '♀';
    
    return `
        <div class="detection-card ${statusClass} ${alertClass}" data-id="${detection.track_id}">
            <div class="detection-header">
                <span class="detection-id">ID: ${detection.track_id}</span>
                <span class="detection-status ${detection.status.toLowerCase()}">${detection.status}</span>
            </div>
            <div class="detection-info">
                <span>
                    <strong>Name:</strong> ${detection.name}
                </span>
                <span>
                    <span class="gender-icon">${genderIcon}</span>
                    ${detection.gender}
                </span>
            </div>
        </div>
    `;
}

async function updateAlerts() {
    try {
        const response = await fetch(`${API_BASE}/alerts`);
        const data = await response.json();
        
        const container = document.getElementById('alertsList');
        
        if (!data.alerts || data.alerts.length === 0) {
            container.innerHTML = '<div class="no-alerts">No alerts</div>';
            return;
        }
        
        // Show latest alerts first
        const alertsHtml = data.alerts
            .reverse()
            .map(alert => `
                <div class="alert-item">
                    <div class="alert-time">${alert.time}</div>
                    <div class="alert-message">${alert.message}</div>
                </div>
            `)
            .join('');
        
        container.innerHTML = alertsHtml;
        
    } catch (error) {
        console.error('Failed to fetch alerts:', error);
    }
}

async function clearAlerts() {
    try {
        await fetch(`${API_BASE}/alerts/clear`, { method: 'POST' });
        document.getElementById('alertsList').innerHTML = '<div class="no-alerts">No alerts</div>';
    } catch (error) {
        console.error('Failed to clear alerts:', error);
    }
}

async function updateEmployees() {
    try {
        const response = await fetch(`${API_BASE}/employees`);
        const data = await response.json();
        const container = document.getElementById('employeesList');
        if (!data.employees || data.employees.length === 0) {
            container.innerHTML = '<div class="no-employees" style="text-align:center; color:#999; padding:20px; font-style:italic;">No registered employees</div>';
            return;
        }
        container.innerHTML = data.employees.map(emp => `
            <div class="stat-item" style="flex-direction:column; align-items:flex-start; gap:4px;">
                <span class="stat-label">ID: ${emp.employee_id || 'N/A'}</span>
                <span class="stat-value">${emp.name}</span>
                <span class="stat-label" style="font-size:10px;">Registered: ${emp.registered_at || 'N/A'}</span>
            </div>
        `).join('');
    } catch (e) {
        console.error('Failed to fetch employees:', e);
    }
}

function updateGrid(count) {
    const container = document.querySelector('.video-container');
    container.innerHTML = '';
    
    container.style.display = 'grid';
    container.style.gap = '10px';
    
    // Make columns fluid
    if(count === 1) container.style.gridTemplateColumns = '1fr';
    else if(count === 2) container.style.gridTemplateColumns = '1fr 1fr';
    else if(count === 4) container.style.gridTemplateColumns = '1fr 1fr';
    else if(count === 6) container.style.gridTemplateColumns = '1fr 1fr 1fr';
    else if(count === 8) container.style.gridTemplateColumns = '1fr 1fr 1fr 1fr';
    else if(count === 10) container.style.gridTemplateColumns = 'repeat(5, 1fr)';

    container.style.aspectRatio = 'auto'; // Disable 16/9 lock on container
    container.style.height = 'auto';
    container.style.minHeight = '300px';
    container.style.padding = '10px';
    container.style.backgroundColor = '#222';

    if(count === 1) { 
        container.style.aspectRatio = '16/9'; 
        container.style.padding = '0'; 
    }

    for(let i=0; i<count; i++) {
        const wrapper = document.createElement('div');
        wrapper.style.position = 'relative';
        wrapper.style.aspectRatio = '16/9'; // Lock inner tiles to 16:9
        wrapper.style.backgroundColor = '#000';
        wrapper.style.borderRadius = '8px';
        wrapper.style.overflow = 'hidden';
        wrapper.style.border = '1px solid #444';
        wrapper.style.width = '100%';

        const img = document.createElement('img');
        img.className = 'videoFeed';
        img.style.width = '100%';
        img.style.height = '100%';
        img.style.objectFit = 'cover';
        img.style.display = 'none'; // hidden by default until active
        wrapper.appendChild(img);

        const noFeed = document.createElement('div');
        noFeed.className = 'noFeedText';
        noFeed.style.position = 'absolute';
        noFeed.style.top = '50%';
        noFeed.style.left = '50%';
        noFeed.style.transform = 'translate(-50%, -50%)';
        noFeed.style.color = '#999';
        noFeed.style.textAlign = 'center';
        noFeed.textContent = `Cam ${i+1}`;
        wrapper.appendChild(noFeed);

        container.appendChild(wrapper);
    }
    
    // add .active css logic dynamically since we use style.display above
    const styleId = 'dynamicGridStyle';
    let style = document.getElementById(styleId);
    if (!style) {
        style = document.createElement('style');
        style.id = styleId;
        document.head.appendChild(style);
    }
    style.innerHTML = '.videoFeed.active { display: block !important; } .noFeedText.hidden { display: none !important; }';
}