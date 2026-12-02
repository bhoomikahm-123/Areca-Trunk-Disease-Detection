
const API_BASE_URL = "http://127.0.0.1:5000";

let selectedImage = null;
let liveWeather = null;



// ============================================================
// PAGE ELEMENTS
// ============================================================

const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const imagePreview = document.getElementById("imagePreview");

// Your HTML does not have previewContainer.
// The upload area itself is used for the preview.
const uploadContent = document.getElementById("uploadContent");

const removeImageBtn = document.getElementById("removeImageButton");

const locationBtn = document.getElementById("locationButton");

const locationStatus =
    document.getElementById("locationStatus");

const weatherCard =
    document.getElementById("weatherCard");

const temperatureElement =
    document.getElementById("temperature");

const humidityElement =
    document.getElementById("humidity");

const rainfallElement =
    document.getElementById("rainfall");

const weatherTimeElement =
    document.getElementById("weatherTime");

const coordinatesElement =
    document.getElementById("coordinates");

const predictBtn = document.getElementById("predictButton");

const predictionStatus =
    document.getElementById("predictionStatus");

const resultCard =
    document.getElementById("resultCard");

const predictedClassElement =
    document.getElementById("predictedClass");

const confidenceElement =
    document.getElementById("confidence");

const healthyProbability =
    document.getElementById("healthyProbability");

const bleedingProbability =
    document.getElementById("bleedingProbability");

const crackingProbability =
    document.getElementById("crackingProbability");

const healthyBar =
    document.getElementById("healthyBar");

const bleedingBar =
    document.getElementById("bleedingBar");

const crackingBar =
    document.getElementById("crackingBar");

const resultTemperature =
    document.getElementById("resultTemperature");

const resultHumidity =
    document.getElementById("resultHumidity");

const resultRainfall =
    document.getElementById("resultRainfall");




// ============================================================
// INITIAL STATE
// ============================================================

if (predictBtn) {
    predictBtn.disabled = true;
}

if (weatherCard) {
    weatherCard.classList.add("hidden");
}

if (resultCard) {
    resultCard.classList.add("hidden");
}


// ============================================================
// IMAGE UPLOAD
// ============================================================

if (uploadArea && imageInput) {

    uploadArea.addEventListener("click", () => {
        imageInput.click();
    });

    uploadArea.addEventListener("dragover", (event) => {
        event.preventDefault();
        uploadArea.classList.add("drag-over");
    });

    uploadArea.addEventListener("dragleave", () => {
        uploadArea.classList.remove("drag-over");
    });

    uploadArea.addEventListener("drop", (event) => {
        event.preventDefault();

        uploadArea.classList.remove("drag-over");

        const files = event.dataTransfer.files;

        if (files.length > 0) {
            handleImage(files[0]);
        }
    });
}


if (imageInput) {

    imageInput.addEventListener("change", (event) => {

        const file = event.target.files[0];

        if (file) {
            handleImage(file);
        }
    });
}



// ============================================================
// HANDLE IMAGE
// ============================================================

function handleImage(file) {

    if (!file.type.startsWith("image/")) {

        alert("Please select a valid image file.");

        return;
    }

    selectedImage = file;

    const reader = new FileReader();

    reader.onload = function (event) {

        imagePreview.src = event.target.result;

        imagePreview.classList.add("visible");

        uploadContent.classList.add("hidden");

        removeImageBtn.classList.remove("hidden");

        updatePredictButton();
    };

    reader.readAsDataURL(file);

    
}


// ============================================================
// REMOVE IMAGE
// ============================================================

if (removeImageBtn) {

    removeImageBtn.addEventListener("click", () => {

        selectedImage = null;

        imageInput.value = "";

        imagePreview.src = "";

        imagePreview.classList.remove("visible");

        uploadContent.classList.remove("hidden");

        removeImageBtn.classList.add("hidden");

        resultCard.classList.add("hidden");

        if (predictionStatus) {
            predictionStatus.textContent = "";
        }

        updatePredictButton();
    });
}



// ============================================================
// LIVE LOCATION
// ============================================================

if (locationBtn) {

    locationBtn.addEventListener("click", requestLiveLocation);
}


function requestLiveLocation() {

    liveWeather = null;

    if (weatherCard) {
        weatherCard.classList.add("hidden");
    }

    if (locationStatus) {

        locationStatus.textContent =
            "Requesting your current location...";

        locationStatus.className =
            "status-message loading";
    }

    if (locationBtn) {

        locationBtn.disabled = true;

        locationBtn.textContent =
            "📍 Getting Live Location...";
    }

    updatePredictButton();


    // --------------------------------------------------------
    // Check browser support
    // --------------------------------------------------------

    if (!navigator.geolocation) {

        showLocationError(
            "Geolocation is not supported by this browser."
        );

        return;
    }


    // --------------------------------------------------------
    // Request CURRENT browser location
    // --------------------------------------------------------

    navigator.geolocation.getCurrentPosition(

        function (position) {

            const latitude = position.coords.latitude;
            const longitude = position.coords.longitude;

            console.log("Live latitude:", latitude);
            console.log("Live longitude:", longitude);
            console.log(
                "Location accuracy:",
                position.coords.accuracy,
                "meters"
            );

            if (locationStatus) {

                locationStatus.textContent =
                    "Live location received. Fetching current weather...";

                locationStatus.className =
                    "status-message loading";
            }

            fetchLiveWeather(latitude, longitude);
        },

        function (error) {

            console.error(
                "Geolocation error:",
                error.code,
                error.message
            );

            let message =
                "Unable to get your current location.";

            if (error.code === error.PERMISSION_DENIED) {

                message =
                    "Location permission was denied. Please allow location access for this website and try again.";
            }

            else if (error.code === error.POSITION_UNAVAILABLE) {

                message =
                    "Your current location is unavailable. Check your device location services and try again.";
            }

            else if (error.code === error.TIMEOUT) {

                message =
                    "Location request timed out. Please try again.";
            }

            showLocationError(message);
        },

        {
            enableHighAccuracy: false,
            timeout: 8000,
            maximumAge: 600000
        }
    );
}


// ============================================================
// FETCH LIVE WEATHER FROM BACKEND
// ============================================================

async function fetchLiveWeather(latitude, longitude) {

    try {

        const url =
            `${API_BASE_URL}/weather?latitude=${encodeURIComponent(latitude)}&longitude=${encodeURIComponent(longitude)}`;

        console.log("Requesting weather:", url);

        const response = await fetch(url);

        const data = await response.json();

        if (!response.ok || data.status !== "success") {

            throw new Error(
                data.message || "Weather request failed."
            );
        }


        // ----------------------------------------------------
        // Store LIVE weather
        // ----------------------------------------------------

        liveWeather = data.weather;


        // ----------------------------------------------------
        // Display weather
        // ----------------------------------------------------

        if (temperatureElement) {

            temperatureElement.textContent = liveWeather.temperature;
        }

        if (humidityElement) {

            humidityElement.textContent = liveWeather.humidity;
        }

        if (rainfallElement) {

            rainfallElement.textContent = liveWeather.rainfall;
        }

        if (weatherTimeElement) {

            weatherTimeElement.textContent =
                liveWeather.time;
        }

        if (coordinatesElement) {

            coordinatesElement.textContent =
                `${liveWeather.latitude.toFixed(6)}, ${liveWeather.longitude.toFixed(6)}`;
        }


        if (weatherCard) {
            weatherCard.classList.remove("hidden");
        }


        if (locationStatus) {

            locationStatus.textContent =
                "✓ Live weather retrieved successfully.";

            locationStatus.className =
                "status-message success";
        }


        if (locationBtn) {

            locationBtn.disabled = false;

            locationBtn.textContent =
                "🔄 Refresh Live Location";
        }


        updatePredictButton();

    }

    catch (error) {

        console.error(
            "Weather error:",
            error
        );

        liveWeather = null;

        if (weatherCard) {
            weatherCard.classList.add("hidden");
        }

        if (locationStatus) {

            locationStatus.textContent =
                `Weather request failed: ${error.message}`;

            locationStatus.className =
                "status-message error";
        }

        if (locationBtn) {

            locationBtn.disabled = false;

            locationBtn.textContent =
                "📍 Try Live Location Again";
        }

        updatePredictButton();
    }
}


// ============================================================
// LOCATION ERROR
// ============================================================

function showLocationError(message) {

    liveWeather = null;

    if (locationStatus) {

        locationStatus.textContent =
            message;

        locationStatus.className =
            "status-message error";
    }

    if (locationBtn) {

        locationBtn.disabled = false;

        locationBtn.textContent =
            "📍 Try Live Location Again";
    }

    if (weatherCard) {
        weatherCard.classList.add("hidden");
    }

    updatePredictButton();
}


// ============================================================
// ENABLE / DISABLE PREDICTION BUTTON
// ============================================================

function updatePredictButton() {

    if (!predictBtn) {
        return;
    }

    const ready =
        selectedImage !== null &&
        liveWeather !== null;

    predictBtn.disabled = !ready;
}


// ============================================================
// PREDICTION
// ============================================================

if (predictBtn) {

    predictBtn.addEventListener("click", runPrediction);
}


async function runPrediction() {

    if (!selectedImage) {

        alert("Please select an arecanut image.");

        return;
    }

    if (!liveWeather) {

        alert(
            "Please allow live location access and retrieve current weather first."
        );

        return;
    }


    predictBtn.disabled = true;

    predictBtn.textContent =
        "Analyzing Image...";


    try {

        const formData = new FormData();

        formData.append(
            "image",
            selectedImage
        );

        formData.append(
            "temperature",
            liveWeather.temperature
        );

        formData.append(
            "humidity",
            liveWeather.humidity
        );

        formData.append(
            "rainfall",
            liveWeather.rainfall
        );


        console.log(
            "Sending prediction request with live environment:",
            {
                temperature: liveWeather.temperature,
                humidity: liveWeather.humidity,
                rainfall: liveWeather.rainfall
            }
        );


        const response = await fetch(
            `${API_BASE_URL}/predict`,
            {
                method: "POST",
                body: formData
            }
        );


        const data = await response.json();


        if (!response.ok || data.status !== "success") {

            throw new Error(
                data.message || "Prediction failed."
            );
        }


        displayPrediction(data);


    }

    catch (error) {

        console.error(
            "Prediction error:",
            error
        );

        alert(
            `Prediction failed: ${error.message}`
        );

    }

    finally {

        predictBtn.disabled = false;

        predictBtn.textContent =
            "🔍 Predict Disease";
    }
}


// ============================================================
// DISPLAY PREDICTION
// ============================================================

function displayPrediction(data) {

    const prediction = data.prediction;
    const environment = data.environment;


    // --------------------------------------------------------
    // Class
    // --------------------------------------------------------

    if (predictedClassElement) {

        predictedClassElement.textContent =
            prediction.class.replaceAll("_", " ");
    }


    // --------------------------------------------------------
    // Confidence
    // --------------------------------------------------------

    if (confidenceElement) {

        confidenceElement.textContent =
            `${(prediction.confidence * 100).toFixed(2)}%`;
    }


    // --------------------------------------------------------
    // Probability bars
    // --------------------------------------------------------

    updateProbability(
        healthyProbability,
        healthyBar,
        prediction.probabilities.Healthy
    );

    updateProbability(
        bleedingProbability,
        bleedingBar,
        prediction.probabilities.Stem_Bleeding
    );

    updateProbability(
        crackingProbability,
        crackingBar,
        prediction.probabilities.Stem_Cracking
    );


    // --------------------------------------------------------
    // Environmental values used by model
    // --------------------------------------------------------

    if (resultTemperature) {

        resultTemperature.textContent =
            `${environment.temperature} °C`;
    }

    if (resultHumidity) {

        resultHumidity.textContent =
            `${environment.humidity} %`;
    }

    if (resultRainfall) {

        resultRainfall.textContent =
            `${environment.rainfall} mm`;
    }


    // --------------------------------------------------------
    // Show result
    // --------------------------------------------------------

    if (resultCard) {

        resultCard.classList.remove("hidden");

        resultCard.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    }
}


// ============================================================
// UPDATE PROBABILITY BAR
// ============================================================

function updateProbability(textElement, barElement, probability) {

    if (!textElement || !barElement) {
        return;
    }

    const percentage = probability * 100;

    textElement.textContent =
        `${percentage.toFixed(2)}%`;

    barElement.style.width =
        `${percentage}%`;

    barElement.setAttribute(
        "aria-valuenow",
        percentage.toFixed(2)
    );
}

