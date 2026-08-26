const form = document.getElementById("image-search-form");
const imageInput = document.getElementById("query-image");
const queryTextInput = document.getElementById("query-text");
const topKInput = document.getElementById("top-k");
const previewImage = document.getElementById("preview-image");
const resultsGrid = document.getElementById("results-grid");
const statusText = document.getElementById("status-text");
const searchBtn = document.getElementById("search-btn");
const cardTemplate = document.getElementById("card-template");
const dropzone = document.getElementById("dropzone");

function scoreLabel(score) {
  if (score >= 0.92) {
    return { text: "Exact", className: "exact" };
  }
  if (score >= 0.85) {
    return { text: "Similar", className: "similar" };
  }
  return { text: "Related", className: "related" };
}

function showPreview(file) {
  if (!file) {
    previewImage.removeAttribute("src");
    return;
  }
  const reader = new FileReader();
  reader.onload = (event) => {
    previewImage.src = event.target?.result;
  };
  reader.readAsDataURL(file);
}

function renderResults(matches) {
  resultsGrid.innerHTML = "";
  if (!matches.length) {
    statusText.textContent = "No similar products found. Try another image.";
    return;
  }

  for (const match of matches) {
    const fragment = cardTemplate.content.cloneNode(true);
    const img = fragment.querySelector(".card-image");
    const title = fragment.querySelector(".card-title");
    const badge = fragment.querySelector(".badge");
    const category = fragment.querySelector(".card-category");
    const price = fragment.querySelector(".card-price");
    const score = fragment.querySelector(".card-score");

    const verdict = scoreLabel(Number(match.similarity));

    img.src = match.image_url;
    img.alt = match.name;
    title.textContent = match.name;
    badge.textContent = verdict.text;
    badge.classList.add(verdict.className);
    category.textContent = `${match.category} | ${match.product_id}`;
    price.textContent = `$${Number(match.price).toFixed(2)}`;
    score.textContent = `Similarity: ${Number(match.similarity).toFixed(3)}`;

    resultsGrid.appendChild(fragment);
  }

  statusText.textContent = `Found ${matches.length} visual matches.`;
}

async function submitImageSearch(file, topK, queryText) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("query", queryText || "");

  const response = await fetch(`/search-by-image?top_k=${topK}`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errorPayload = await response.json().catch(() => ({}));
    throw new Error(errorPayload.detail || "Search request failed.");
  }

  return response.json();
}

imageInput.addEventListener("change", () => {
  showPreview(imageInput.files?.[0]);
});

["dragenter", "dragover"].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  });
});

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) {
    return;
  }
  const dt = new DataTransfer();
  dt.items.add(file);
  imageInput.files = dt.files;
  showPreview(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = imageInput.files?.[0];
  if (!file) {
    statusText.textContent = "Please choose an image file first.";
    return;
  }

  const topK = Number(topKInput.value || 8);
  const queryText = (queryTextInput.value || "").trim();

  searchBtn.disabled = true;
  searchBtn.textContent = "Searching...";
  statusText.textContent = queryText
    ? "Analyzing image + query text and matching products..."
    : "Analyzing your image and matching products...";

  try {
    const payload = await submitImageSearch(file, topK, queryText);
    renderResults(payload.matches || []);
  } catch (error) {
    statusText.textContent = error.message || "Could not complete image search.";
    resultsGrid.innerHTML = "";
  } finally {
    searchBtn.disabled = false;
    searchBtn.textContent = "Find Similar";
  }
});
