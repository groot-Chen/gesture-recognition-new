const statusText = document.getElementById('status');
const pad = document.getElementById('pad');

let startX = 0;
let startY = 0;

pad.addEventListener('touchstart', (event) => {
  const t = event.touches[0];
  startX = t.clientX;
  startY = t.clientY;
});

pad.addEventListener('touchend', (event) => {
  const t = event.changedTouches[0];
  const dx = t.clientX - startX;
  const dy = t.clientY - startY;

  const absX = Math.abs(dx);
  const absY = Math.abs(dy);
  const threshold = 30;

  if (absX < threshold && absY < threshold) {
    statusText.textContent = 'Gesture: tap';
    return;
  }

  if (absX > absY) {
    statusText.textContent = dx > 0 ? 'Gesture: swipe right' : 'Gesture: swipe left';
  } else {
    statusText.textContent = dy > 0 ? 'Gesture: swipe down' : 'Gesture: swipe up';
  }
});
