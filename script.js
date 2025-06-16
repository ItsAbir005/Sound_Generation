document.addEventListener('DOMContentLoaded', function() {
    console.log("--- JS: DOMContentLoaded event fired. Script is running. ---");

    const generateButton = document.getElementById('generateButton');
    const seedInput = document.getElementById('seedInput');
    const loadingIndicator = document.getElementById('loadingIndicator');
    const audioPlayer = document.getElementById('audioPlayer');
    const errorMessageBox = document.getElementById('errorMessageBox');
    const errorMessage = document.getElementById('errorMessage');
    const downloadLinkContainer = document.getElementById('downloadLinkContainer'); 
    const downloadLink = document.getElementById('downloadLink');            

    if (!generateButton) {
        console.error("--- JS ERROR: 'generateButton' element not found! Check index.html ID. ---");
        return;
    } else {
        console.log("--- JS: 'generateButton' element found. ---");
    }
    if (!seedInput) {
        console.error("--- JS ERROR: 'seedInput' element not found! Check index.html ID. ---");
    }
    if (!loadingIndicator) {
        console.error("--- JS ERROR: 'loadingIndicator' element not found! Check index.html ID. ---");
    }
    if (!audioPlayer) {
        console.error("--- JS ERROR: 'audioPlayer' element not found! Check index.html ID. ---");
    }
    if (!errorMessageBox) {
        console.error("--- JS ERROR: 'errorMessageBox' element not found! Check index.html ID. ---");
    }
    if (!errorMessage) {
        console.error("--- JS ERROR: 'errorMessage' element not found! Check index.html ID. ---");
    }
    if (!downloadLinkContainer) {
        console.error("--- JS ERROR: 'downloadLinkContainer' element not found! Make sure index.html is updated. ---");
    }
    if (!downloadLink) {
        console.error("--- JS ERROR: 'downloadLink' element not found! Make sure index.html is updated. ---");
    }

    async function showErrorMessage(message) {
        errorMessage.textContent = message;
        errorMessageBox.classList.remove('hidden');
        errorMessageBox.classList.add('animate-fadeIn');
        console.log(`--- JS: Displaying error message: ${message} ---`);
        setTimeout(() => {
            errorMessageBox.classList.remove('animate-fadeIn');
            errorMessageBox.classList.add('animate-fadeOut');
            setTimeout(() => {
                errorMessageBox.classList.add('hidden');
                errorMessage.textContent = ''; 
                console.log("--- JS: Error message hidden. ---");
            }, 500);
        }, 8000); 
    }

    function hideErrorMessage() {
        errorMessageBox.classList.add('hidden');
        errorMessage.textContent = '';
        console.log("--- JS: Hiding previous error message. ---");
    }
    function resetPlayerAndDownload() {
        audioPlayer.removeAttribute('src');
        audioPlayer.load(); 
        if (downloadLinkContainer) {
            downloadLinkContainer.classList.add('hidden');
        }
        if (downloadLink) {
            downloadLink.href = '#'; 
            downloadLink.textContent = 'Download MIDI'; 
        }
    }


    generateButton.addEventListener('click', async () => {
        console.log("--- JS: Generate button clicked! Initiating music generation request. ---");
        hideErrorMessage(); 
        resetPlayerAndDownload();
        loadingIndicator.classList.remove('hidden');

        const seed_text = seedInput.value.trim();
        console.log(`--- JS: Seed text for request: '${seed_text}' ---`);

        try {
            console.log("--- JS: Sending fetch request to /generate-music (POST)... ---");
            const response = await fetch('/generate-music', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ seed_text: seed_text }),
            });
            console.log(`--- JS: Fetch request completed. Response status: ${response.status} ${response.statusText} ---`);

            if (!response.ok) {
                let errorText = `HTTP error! Status: ${response.status}`;
                let rawResponseContent = '';
                try {
                    rawResponseContent = await response.text(); 
                    const errorJson = JSON.parse(rawResponseContent);
                    errorText = errorJson.error || `Server responded with status ${response.status} but no specific error message.`;
                    console.error(`--- JS ERROR: Server JSON error: ${errorText} ---`);
                } catch (jsonParseError) {
                    errorText = `Server responded with status ${response.status}, but response was not valid JSON. Raw: ${rawResponseContent.substring(0, 200)}...`;
                    console.error(`--- JS ERROR: Failed to parse server error response as JSON. Raw text:`, rawResponseContent, jsonParseError);
                }
                showErrorMessage(errorText);
                return;
            }

            const data = await response.json(); 
            console.log("--- JS: Successfully received and parsed JSON response from backend. ---", data);
            const midiFilename = data.midi_file;

            if (midiFilename) {
                const midiUrl = `/download-music/${midiFilename}`;
                audioPlayer.src = midiUrl;
                audioPlayer.load(); 
                console.log(`--- JS: Attempting to play MIDI from: ${midiUrl} ---`);
                if (downloadLink) {
                    downloadLink.href = midiUrl;
                    downloadLink.textContent = `Download: ${midiFilename}`; // Display the filename for clarity
                    if (downloadLinkContainer) {
                        downloadLinkContainer.classList.remove('hidden'); // Make the download link visible
                        console.log("--- JS: Download link container made visible. ---");
                    }
                }

                audioPlayer.play().then(() => {
                    console.log("--- JS: Audio playback started successfully. ---");
                }).catch(e => {
                    console.error("--- JS ERROR: Error playing audio:", e);
                    showErrorMessage("Music generated, but playback failed. Your browser might not support direct MIDI playback. Try downloading it.");
                });
            } else {
                showErrorMessage('No music file received from the server.');
                console.error("--- JS ERROR: 'midi_file' not found in response data. ---");
            }

        } catch (error) {
            console.error('--- JS FATAL ERROR: An error occurred during fetch or processing:', error);
            showErrorMessage(`A network or processing error occurred: ${error.message}`);
        } finally {
            loadingIndicator.classList.add('hidden');
            console.log("--- JS: Loading indicator hidden. ---");
        }
    });
    async function testConnection() {
        try {
            console.log("--- JS: Testing connection to /test-connection... ---");
            const response = await fetch('/test-connection');
            console.log(`--- JS: Connection Test Response status: ${response.status} ${response.statusText} ---`);
            if (response.ok) {
                const text = await response.text();
                console.log(`--- JS: Connection Test Succeeded! Response: ${text} ---`);
            } else {
                const errorText = await response.text();
                console.error(`--- JS ERROR: Connection Test Failed! Raw Response: ${errorText} ---`);
                showErrorMessage(`Connection test failed: Server responded with ${response.status}. Check terminal for errors.`);
            }
        } catch (e) {
            console.error("--- JS FATAL ERROR: Could not reach /test-connection:", e);
            showErrorMessage(`Network error during connection test: ${e.message}. Is Flask server running?`);
        }
    }

    setTimeout(testConnection, 1000);

    const style = document.createElement('style');
    style.innerHTML = `
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes fadeOut {
            from { opacity: 1; transform: translateY(0); }
            to { opacity: 0; transform: translateY(-10px); }
        }
        .animate-fadeIn {
            animation: fadeIn 0.5s ease-out forwards;
        }
        .animate-fadeOut {
            animation: fadeOut 0.5s ease-in forwards;
        }
    `;
    document.head.appendChild(style);
});