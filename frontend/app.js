const form = document.getElementById("image-search-form");
const imageInput = document.getElementById("query-image");
const queryTextInput = document.getElementById("query-text");
const topKInput = document.getElementById("top-k");
const previewImage = document.getElementById("preview-image");
const resultsGrid = document.getElementById("results-grid");
const statusText = document.getElementById("status-text");
const searchBtn = document.getElementById("search-btn");
const cardTemplate = document.getElementById("card-template");
const imageTrigger = document.getElementById("image-trigger");
const imageMenu = document.getElementById("image-menu");
const queryPreview = document.getElementById("query-preview");
const previewName = document.getElementById("preview-name");
const removeImage = document.getElementById("remove-image");
const menuStatus = document.getElementById("menu-status");
const queryTextPlaceholder = queryTextInput?.placeholder || "";
const newFeatureCallout = document.getElementById("new-feature-callout");
const calloutClose = document.getElementById("callout-close");
const typingIndicator = document.getElementById("typing-indicator");

// Initialize: ensure menu is hidden by default
imageMenu.hidden = true;
imageTrigger.setAttribute("aria-expanded", "false");

// Initialize callout based on localStorage
if (localStorage.getItem("staples-vision-image-callout-dismissed") !== "true") {
  newFeatureCallout.hidden = false;
} else {
  newFeatureCallout.hidden = true;
}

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
    previewName.textContent = "";
    queryPreview.hidden = true;
    return;
  }
  previewName.textContent = file.name;
  queryPreview.hidden = false;
  const reader = new FileReader();
  reader.onload = (event) => {
    previewImage.src = event.target?.result;
  };
  reader.readAsDataURL(file);
}

function renderResults(matches, excludedCount) {
  resultsGrid.innerHTML = "";
  if (!matches.length) {
    statusText.textContent = excludedCount
      ? `0 results — products were excluded as they did not visually match your image.`
      : "No similar products found. Try another image.";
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
    const stars = fragment.querySelector(".card-stars");
    const ratingCount = fragment.querySelector(".card-rating-count");

    const verdict = scoreLabel(Number(match.similarity));
    const simNum = Number(match.similarity);

    // Item / Model numbers derived from product_id
    const numericId = match.product_id.replace(/\D/g, "") || "1001";
    const itemNum = `245${numericId.padStart(5, "0")}`;
    const modelNum = numericId.padStart(4, "0");

    // Star rating based on similarity
    let starRating;
    if (simNum >= 0.92) starRating = 5;
    else if (simNum >= 0.87) starRating = 4.5;
    else if (simNum >= 0.82) starRating = 4;
    else if (simNum >= 0.76) starRating = 3.5;
    else starRating = 3;

    let starsHtml = "";
    for (let i = 1; i <= 5; i++) {
      if (i <= Math.floor(starRating)) {
        starsHtml += `<span class="star star--full">&#9733;</span>`;
      } else if (i === Math.ceil(starRating) && starRating % 1 >= 0.5) {
        starsHtml += `<span class="star star--half">&#9733;</span>`;
      } else {
        starsHtml += `<span class="star star--empty">&#9733;</span>`;
      }
    }

    const reviewCount = 5 + (parseInt(numericId.slice(-2), 10) % 90);

    img.src = match.image_url;
    img.alt = match.name;
    title.textContent = match.name;
    badge.textContent = verdict.text;
    badge.classList.add(verdict.className);
    category.textContent = `Item:\u00a0${itemNum}\u00a0\u00a0\u00a0Model:\u00a0${modelNum}`;
    stars.innerHTML = starsHtml;
    ratingCount.textContent = reviewCount;
    price.textContent = `$${Number(match.price).toFixed(2)}`;
    score.textContent = `Similarity: ${simNum.toFixed(3)}`;

    resultsGrid.appendChild(fragment);
  }

  if (excludedCount) {
    const productWord = matches.length === 1 ? "result" : "results";
    statusText.textContent = `${matches.length} ${productWord} for visual match`;
  } else {
    statusText.textContent = `${matches.length} ${matches.length === 1 ? "result" : "results"} for visual match`;
  }
}

async function submitImageSearch(file, topK, queryText) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("text_query", queryText || "");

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

imageTrigger.addEventListener("click", () => {
  newFeatureCallout.hidden = true;
  localStorage.setItem("staples-vision-image-callout-dismissed", "true");
  imageMenu.hidden = !imageMenu.hidden;
  imageTrigger.setAttribute("aria-expanded", String(!imageMenu.hidden));
});

calloutClose.addEventListener("click", () => {
  newFeatureCallout.hidden = true;
  localStorage.setItem("staples-vision-image-callout-dismissed", "true");
});

imageInput.addEventListener("change", () => {
  showPreview(imageInput.files?.[0]);
  menuStatus.textContent = imageInput.files?.[0] ? "Image ready to search." : "";
});

queryTextInput.addEventListener("focus", () => {
  queryTextInput.placeholder = "";
});

queryTextInput.addEventListener("blur", () => {
  if (!queryTextInput.value.trim()) {
    queryTextInput.placeholder = queryTextPlaceholder;
  }
});

queryTextInput.addEventListener("input", () => {
  typingIndicator.hidden = Boolean(queryTextInput.value.trim());
});

removeImage.addEventListener("click", () => {
  imageInput.value = "";
  showPreview(null);
  menuStatus.textContent = "";
});

document.addEventListener("click", (event) => {
  // Don't close menu if clicking inside image-search-control
  const control = event.target.closest(".image-search-control");
  if (control) {
    return;
  }
  // Close menu if clicking outside
  imageMenu.hidden = true;
  imageTrigger.setAttribute("aria-expanded", "false");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = imageInput.files?.[0];
  if (!file) {
    statusText.textContent = "Please choose an image file first.";
    menuStatus.textContent = "Choose an image before searching.";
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
    menuStatus.textContent = "Search complete.";
    // Close the menu after a successful search
    imageMenu.hidden = true;
    imageTrigger.setAttribute("aria-expanded", "false");
  } catch (error) {
    statusText.textContent = error.message || "Could not complete image search.";
    resultsGrid.innerHTML = "";
  } finally {
    searchBtn.disabled = false;
    searchBtn.textContent = "Find similar";
  }
});
