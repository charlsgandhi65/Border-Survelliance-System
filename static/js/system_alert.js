(function () {
  function playAlarm() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      return;
    }

    const context = new AudioContextClass();
    const start = context.currentTime + 0.05;
    const beepTimes = [0, 0.28, 0.56, 0.84, 1.12];

    beepTimes.forEach((offset) => {
      const oscillator = context.createOscillator();
      const gainNode = context.createGain();

      oscillator.type = "square";
      oscillator.frequency.value = 880;
      gainNode.gain.value = 0.0001;

      oscillator.connect(gainNode);
      gainNode.connect(context.destination);

      const beepStart = start + offset;
      const beepEnd = beepStart + 0.18;

      gainNode.gain.setValueAtTime(0.0001, beepStart);
      gainNode.gain.exponentialRampToValueAtTime(0.2, beepStart + 0.02);
      gainNode.gain.exponentialRampToValueAtTime(0.0001, beepEnd);

      oscillator.start(beepStart);
      oscillator.stop(beepEnd + 0.02);
    });

    window.setTimeout(() => {
      if (context.state !== "closed") {
        context.close().catch(() => {});
      }
    }, 2000);
  }

  function initAlert(alertElement) {
    if (!alertElement) {
      return;
    }

    const alertKey = alertElement.getAttribute("data-alert-key") || "high-alert";
    const dismissedKey = `systemAlertDismissed:${alertKey}`;
    const isDismissed = window.localStorage.getItem(dismissedKey) === "1";
    let alarmPlayed = false;

    if (isDismissed) {
      alertElement.remove();
      return;
    }

    const closeButton = alertElement.querySelector(".system-alert-close");
    if (closeButton) {
      closeButton.addEventListener("click", () => {
        window.localStorage.setItem(dismissedKey, "1");
        alertElement.remove();
      });
    }

    if (alertElement.getAttribute("data-alert-sound") === "1") {
      const triggerAlarm = () => {
        if (alarmPlayed) {
          return;
        }

        alarmPlayed = true;
        playAlarm();
      };

      triggerAlarm();

      const resumeOnFirstInteraction = () => {
        if (!alarmPlayed) {
          triggerAlarm();
        }

        window.removeEventListener("click", resumeOnFirstInteraction);
        window.removeEventListener("touchstart", resumeOnFirstInteraction);
        window.removeEventListener("keydown", resumeOnFirstInteraction);
      };

      window.addEventListener("click", resumeOnFirstInteraction, { once: true });
      window.addEventListener("touchstart", resumeOnFirstInteraction, { once: true });
      window.addEventListener("keydown", resumeOnFirstInteraction, { once: true });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-system-alert='high']").forEach(initAlert);
  });
})();
