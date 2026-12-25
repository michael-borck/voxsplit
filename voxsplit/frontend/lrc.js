/* Sync-safe LRC parser, serializer, and timing helpers.
 * Mirrors Karaoke Stage's LrcRenderer Enhanced LRC format:
 *   [mm:ss.xx]<mm:ss.xx>Word <mm:ss.xx>by <mm:ss.xx>word
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.VoxLrc = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  let nextLineId = 1;

  function formatTimestamp(seconds) {
    const clamped = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
    const totalCs = Math.round(clamped * 100);
    const minutes = Math.floor(totalCs / 6000);
    const remCs = totalCs % 6000;
    const secs = Math.floor(remCs / 100);
    const cs = remCs % 100;
    return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
  }

  function parseTagTime(minStr, secStr, fracStr) {
    const minutes = parseInt(minStr, 10);
    const seconds = parseInt(secStr, 10);
    const ms = fracStr ? parseInt(fracStr.padEnd(3, "0").slice(0, 3), 10) : 0;
    return minutes * 60 + seconds + ms / 1000;
  }

  function parseWordTimings(text, lineTime) {
    const wordRegex = /<(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?>/g;
    const rawWords = [];
    let match;
    let lastIndex = 0;

    while ((match = wordRegex.exec(text)) !== null) {
      const before = text.slice(lastIndex, match.index);
      if (before) {
        if (rawWords.length > 0) {
          rawWords[rawWords.length - 1].text += before;
        } else {
          rawWords.push({ time: lineTime, text: before });
        }
      }
      const time = parseTagTime(match[1], match[2], match[3]);
      rawWords.push({ time, text: "" });
      lastIndex = wordRegex.lastIndex;
    }

    if (rawWords.length > 0 && lastIndex < text.length) {
      rawWords[rawWords.length - 1].text += text.slice(lastIndex);
    }

    const cleaned = rawWords
      .map((w) => ({ time: w.time, text: w.text.trim() }))
      .filter((w) => w.text.length > 0);

    return cleaned.length > 0 ? cleaned : null;
  }

  function parseLrc(text) {
    const meta = [];
    const lines = [];
    const rawLines = String(text || "").split(/\r?\n/);

    for (const raw of rawLines) {
      const trimmed = raw.trim();
      if (!trimmed) continue;

      const metaMatch = trimmed.match(/^\[([a-z]+):(.*)\]$/i);
      if (metaMatch) {
        meta.push({ tag: metaMatch[1].toLowerCase(), value: metaMatch[2].trim() });
        continue;
      }

      const timeRegex = /\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]/g;
      const timestamps = [];
      let match;
      let lastIndex = 0;
      while ((match = timeRegex.exec(trimmed)) !== null) {
        timestamps.push(parseTagTime(match[1], match[2], match[3]));
        lastIndex = timeRegex.lastIndex;
      }
      if (timestamps.length === 0) continue;

      const lyricBody = trimmed.slice(lastIndex).trim();
      const words = lyricBody ? parseWordTimings(lyricBody, timestamps[0]) : null;

      for (const ts of timestamps) {
        const shift = ts - timestamps[0];
        lines.push({
          id: nextLineId++,
          time: ts,
          isBreak: !lyricBody,
          text: words ? words.map((w) => w.text).join(" ") : lyricBody,
          words: words ? words.map((w) => ({ time: Math.max(0, w.time + shift), text: w.text })) : null,
        });
      }
    }

    lines.sort((a, b) => a.time - b.time);
    return { meta, lines };
  }

  function serializeLrc(doc) {
    const out = [];
    const meta = Array.isArray(doc?.meta) ? doc.meta : [];
    for (const m of meta) {
      if (m && m.tag && m.value !== undefined) {
        out.push(`[${m.tag}:${String(m.value).trim()}]`);
      }
    }
    if (out.length > 0) out.push("");

    const sorted = [...(doc?.lines || [])].sort((a, b) => a.time - b.time);
    for (const line of sorted) {
      if (line.isBreak) {
        out.push(`[${formatTimestamp(line.time)}]`);
        continue;
      }
      if (Array.isArray(line.words) && line.words.length > 0) {
        const kept = line.words
          .map((w) => ({ time: Math.max(0, w.time), text: String(w.text || "").trim() }))
          .filter((w) => w.text.length > 0);
        if (kept.length === 0) continue;
        const startTs = formatTimestamp(Math.min(Math.max(0, line.time), kept[0].time));
        const body = kept
          .map((w, idx) => `<${formatTimestamp(w.time)}>${w.text}${idx < kept.length - 1 ? " " : ""}`)
          .join("");
        out.push(`[${startTs}]${body}`);
      } else {
        const text = String(line.text || "").trim();
        if (!text) continue;
        out.push(`[${formatTimestamp(line.time)}]${text}`);
      }
    }

    return out.join("\n").trimEnd() + "\n";
  }

  function shiftLine(line, deltaSec) {
    if (!line || !Number.isFinite(deltaSec)) return;
    const minWordTime = Array.isArray(line.words) && line.words.length > 0
      ? Math.min(line.time, ...line.words.map((w) => w.time))
      : line.time;
    const effectiveDelta = Math.max(-minWordTime, deltaSec);
    line.time = Math.max(0, line.time + effectiveDelta);
    if (Array.isArray(line.words)) {
      for (const w of line.words) {
        w.time = Math.max(0, w.time + effectiveDelta);
      }
    }
  }

  function retimeLine(line, newTimeSec) {
    if (!line || !Number.isFinite(newTimeSec)) return;
    const delta = Math.max(0, newTimeSec) - line.time;
    shiftLine(line, delta);
  }

  function shiftAll(doc, deltaSec) {
    if (!doc || !Array.isArray(doc.lines) || !Number.isFinite(deltaSec)) return;
    for (const line of doc.lines) {
      shiftLine(line, deltaSec);
    }
  }

  function findActivePosition(lines, currentTimeSec) {
    if (!Array.isArray(lines) || lines.length === 0) {
      return { lineIndex: -1, wordIndex: -1 };
    }
    let left = 0;
    let right = lines.length - 1;
    let lineIndex = -1;
    while (left <= right) {
      const mid = (left + right) >> 1;
      if (lines[mid].time <= currentTimeSec) {
        lineIndex = mid;
        left = mid + 1;
      } else {
        right = mid - 1;
      }
    }
    if (lineIndex < 0) return { lineIndex: -1, wordIndex: -1 };

    const line = lines[lineIndex];
    let wordIndex = -1;
    if (Array.isArray(line.words)) {
      for (let i = line.words.length - 1; i >= 0; i--) {
        if (line.words[i].time <= currentTimeSec) {
          wordIndex = i;
          break;
        }
      }
    }
    return { lineIndex, wordIndex };
  }

  return {
    formatTimestamp,
    parseLrc,
    serializeLrc,
    shiftLine,
    retimeLine,
    shiftAll,
    findActivePosition,
  };
});
