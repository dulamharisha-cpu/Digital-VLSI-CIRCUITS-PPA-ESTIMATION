document.addEventListener("DOMContentLoaded", () => {
    const categorySelect = document.getElementById("category");
    const circuitSelect = document.getElementById("circuit");
    const predictBtn = document.getElementById("predictBtn");
    const status = document.getElementById("status");

    const results = document.getElementById("results");
    const selectedCategory = document.getElementById("selectedCategory");
    const selectedCircuit = document.getElementById("selectedCircuit");

    const powerElement = document.getElementById("power");
    const delayElement = document.getElementById("delay");
    const areaElement = document.getElementById("area");
    const explanationElement = document.getElementById("explanation");

    const geminiBtn = document.getElementById("geminiBtn");
    const geminiStatus = document.getElementById("geminiStatus");
    const geminiExplanation = document.getElementById("geminiExplanation");

    let circuitData = {};
    let currentPrediction = null;

    function setStatus(message, isError = false) {
        if (!status) return;
        status.textContent = message;
        status.style.color = isError ? "red" : "green";
    }

    function setGeminiStatus(message, isError = false) {
        if (!geminiStatus) return;
        geminiStatus.textContent = message;
        geminiStatus.style.color = isError ? "red" : "green";
    }

    function resetCircuitDropdown(message = "Select Circuit") {
        circuitSelect.innerHTML = "";
        const option = document.createElement("option");
        option.value = "";
        option.textContent = message;
        circuitSelect.appendChild(option);
        circuitSelect.disabled = true;
    }

    async function loadCircuits() {
        categorySelect.disabled = true;
        categorySelect.innerHTML = '<option value="">Loading categories...</option>';
        resetCircuitDropdown();

        try {
            const response = await fetch("/api/circuits", {
                method: "GET",
                cache: "no-store"
            });

            if (!response.ok) {
                throw new Error("API error: " + response.status);
            }

            const data = await response.json();

            if (!data || typeof data !== "object" || Array.isArray(data)) {
                throw new Error("Unexpected API response format");
            }

            circuitData = data;

            const categories = Object.keys(circuitData);

            if (categories.length === 0) {
                throw new Error("No categories found in dataset");
            }

            categorySelect.innerHTML =
                '<option value="">Select Category</option>';

            categories.forEach(category => {
                const option = document.createElement("option");
                option.value = category;
                option.textContent = category;
                categorySelect.appendChild(option);
            });

            categorySelect.disabled = false;
            setStatus("Categories loaded successfully.");

        } catch (error) {
            console.error("Category loading error:", error);

            categorySelect.innerHTML =
                '<option value="">Unable to load categories</option>';

            categorySelect.disabled = true;
            resetCircuitDropdown("Select Circuit");

            setStatus("Failed to load categories: " + error.message, true);
        }
    }

    categorySelect.addEventListener("change", () => {
        const selected = categorySelect.value;

        resetCircuitDropdown();

        if (!selected || !circuitData[selected]) {
            return;
        }

        const circuits = circuitData[selected];

        if (!Array.isArray(circuits) || circuits.length === 0) {
            resetCircuitDropdown("No circuits available");
            return;
        }

        circuits.forEach(circuit => {
            const option = document.createElement("option");
            option.value = circuit;
            option.textContent = circuit;
            circuitSelect.appendChild(option);
        });

        circuitSelect.disabled = false;
        setStatus("Select a circuit to continue.");
    });

    async function predictPPA() {
        const category = categorySelect.value;
        const circuit = circuitSelect.value;

        if (!category) {
            setStatus("Please select a circuit category.", true);
            return;
        }

        if (!circuit) {
            setStatus("Please select a circuit name.", true);
            return;
        }

        predictBtn.disabled = true;
        predictBtn.textContent = "PREDICTING...";
        setStatus("Generating PPA prediction...");

        if (results) results.hidden = true;
        currentPrediction = null;

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    category: category,
                    circuit: circuit
                })
            });

            const data = await response.json();

            if (!response.ok || data.error) {
                throw new Error(data.error || "Prediction failed");
            }

            if (
                data.power === undefined ||
                data.delay === undefined ||
                data.area === undefined
            ) {
                throw new Error("Prediction response is missing PPA values");
            }

            currentPrediction = {
                category: category,
                circuit: circuit,
                power: data.power,
                delay: data.delay,
                area: data.area
            };

            selectedCategory.textContent = category;
            selectedCircuit.textContent = circuit;

            powerElement.textContent = Number(data.power).toFixed(4);
            delayElement.textContent = Number(data.delay).toFixed(4);
            areaElement.textContent = Number(data.area).toFixed(4);

            explanationElement.textContent =
                data.explanation || "Automatic explanation is not available.";

            if (results) results.hidden = false;

            if (geminiExplanation) geminiExplanation.textContent = "";
            setGeminiStatus("");

            setStatus("PPA prediction completed successfully.");

        } catch (error) {
            console.error("Prediction error:", error);
            setStatus(error.message, true);

        } finally {
            predictBtn.disabled = false;
            predictBtn.textContent = "PREDICT PPA";
        }
    }

    async function generateGeminiExplanation() {
        if (!currentPrediction) {
            setGeminiStatus("First predict a circuit's PPA values.", true);
            return;
        }

        if (!geminiBtn) return;

        geminiBtn.disabled = true;
        geminiBtn.textContent = "GENERATING...";
        setGeminiStatus("Gemini AI is preparing the detailed explanation...");

        try {
            const response = await fetch("/gemini-explanation", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(currentPrediction)
            });

            const data = await response.json();

            if (!response.ok || data.error) {
                throw new Error(data.error || "Gemini explanation failed");
            }

            if (!data.gemini_explanation) {
                throw new Error("Gemini returned an empty explanation");
            }

            geminiExplanation.textContent = data.gemini_explanation;
            setGeminiStatus("Gemini AI explanation generated successfully.");

        } catch (error) {
            console.error("Gemini error:", error);
            setGeminiStatus(error.message, true);

        } finally {
            geminiBtn.disabled = false;
            geminiBtn.textContent = "GENERATE GEMINI AI EXPLANATION";
        }
    }

    predictBtn.addEventListener("click", predictPPA);

    if (geminiBtn) {
        geminiBtn.addEventListener("click", generateGeminiExplanation);
    }

    loadCircuits();
});
