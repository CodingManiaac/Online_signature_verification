const moods = {
  happy: [
    { img: "https://picsum.photos/id/1025/300", quote: "Spread the joy!" },
    { img: "https://picsum.photos/id/1011/300", quote: "Happiness is contagious!" }
  ],
  tired: [
    { img: "https://picsum.photos/id/1016/300", quote: "Rest is productive." },
    { img: "https://picsum.photos/id/1003/300", quote: "Pause. Breathe. Reset." }
  ],
  stressed: [
    { img: "https://picsum.photos/id/1040/300", quote: "You’ve got this!" },
    { img: "https://picsum.photos/id/1056/300", quote: "Let go, just for a moment." }
  ],
  sad: [
    { img: "https://picsum.photos/id/1021/300", quote: "It’s okay to feel this way." },
    { img: "https://picsum.photos/id/1062/300", quote: "You’re not alone." }
  ]
};

let currentMood = "";
let currentSlide = 0;

function startMoodMate() {
  const mood = document.getElementById("moodSelect").value;
  if (!mood) {
    alert("Please select a mood!");
    return;
  }

  currentMood = mood;
  currentSlide = 0;

  document.getElementById("quizSection").classList.add("hidden");
  document.getElementById("carouselSection").classList.remove("hidden");
  document.getElementById("apiQuote").classList.remove("hidden");

  updateCarousel();
  fetchQuote();
}

function updateCarousel() {
  const data = moods[currentMood];
  const slide = data[currentSlide];

  document.getElementById("carouselContent").innerHTML = `
    <img src="${slide.img}" alt="Mood image">
    <p><strong>${slide.quote}</strong></p>
  `;
}

function nextSlide() {
  const data = moods[currentMood];
  currentSlide = (currentSlide + 1) % data.length;
  updateCarousel();
}

function prevSlide() {
  const data = moods[currentMood];
  currentSlide = (currentSlide - 1 + data.length) % data.length;
  updateCarousel();
}

function fetchQuote() {
  fetch("https://type.fit/api/quotes")
    .then(res => res.json())
    .then(data => {
      const random = data[Math.floor(Math.random() * data.length)];
      document.getElementById("quoteText").innerText = `"${random.text}"`;
    })
    .catch(err => {
      // fallback quote if API fails
      const fallbackQuotes = [
        "Be your own source of light today.",
        "You are stronger than you feel.",
        "One small positive thought can change your whole day.",
        "Smile. It suits you.",
        "Peace begins with a deep breath."
      ];
      const random = fallbackQuotes[Math.floor(Math.random() * fallbackQuotes.length)];
      document.getElementById("quoteText").innerText = `"${random}"`;
    });
}
