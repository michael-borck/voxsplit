import assert from "node:assert/strict";
import { test } from "node:test";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const VoxLrc = require("../voxsplit/frontend/lrc.js");

test("round-trip parse and serialize Enhanced LRC with breaks and metadata", () => {
  const input = [
    "[ti:Mr. Brightside]",
    "[ar:The Killers]",
    "",
    "[00:12.34]<00:12.34>Coming <00:12.70>out <00:12.95>of <00:13.10>my <00:13.35>cage",
    "[00:18.00]",
    "[00:24.50]Plain line without word tags",
  ].join("\n");

  const doc = VoxLrc.parseLrc(input);
  assert.equal(doc.meta.length, 2);
  assert.equal(doc.lines.length, 3);
  assert.equal(doc.lines[0].words.length, 5);
  assert.equal(doc.lines[1].isBreak, true);
  assert.equal(doc.lines[2].words, null);

  // Sync-safe word edit: fix typo + remove a word without touching timestamps.
  doc.lines[0].words[4].text = "stage";
  doc.lines[0].words[1].text = "";

  const out = VoxLrc.serializeLrc(doc);
  assert.match(out, /\[ti:Mr\. Brightside\]/);
  assert.match(out, /\[ar:The Killers\]/);
  assert.match(
    out,
    /\[00:12\.34\]<00:12\.34>Coming <00:12\.95>of <00:13\.10>my <00:13\.35>stage/
  );
  assert.match(out, /\[00:18\.00\]/);
  assert.match(out, /\[00:24\.50\]Plain line without word tags/);
});

test("shiftLine, retimeLine, and shiftAll preserve internal word spacing and clamp at 0", () => {
  const doc = VoxLrc.parseLrc("[00:00.20]<00:00.20>One <00:00.70>two");
  const line = doc.lines[0];

  // Shifting earlier by 0.5s should clamp at 0.00 while preserving the 0.50s gap.
  VoxLrc.shiftLine(line, -0.5);
  assert.equal(VoxLrc.formatTimestamp(line.time), "00:00.00");
  assert.equal(VoxLrc.formatTimestamp(line.words[0].time), "00:00.00");
  assert.equal(VoxLrc.formatTimestamp(line.words[1].time), "00:00.50");

  // Retiming to 10.00s shifts both words cleanly by +10.00s.
  VoxLrc.retimeLine(line, 10.0);
  assert.equal(VoxLrc.formatTimestamp(line.time), "00:10.00");
  assert.equal(VoxLrc.formatTimestamp(line.words[1].time), "00:10.50");

  // Global shiftAll +0.25s.
  VoxLrc.shiftAll(doc, 0.25);
  assert.equal(VoxLrc.formatTimestamp(line.time), "00:10.25");
  assert.equal(VoxLrc.formatTimestamp(line.words[1].time), "00:10.75");
});

test("findActivePosition tracks active line and word accurately", () => {
  const doc = VoxLrc.parseLrc(
    "[00:05.00]<00:05.00>Hello <00:05.50>world\n[00:10.00]Second line"
  );

  assert.deepEqual(VoxLrc.findActivePosition(doc.lines, 2.0), { lineIndex: -1, wordIndex: -1 });
  assert.deepEqual(VoxLrc.findActivePosition(doc.lines, 5.1), { lineIndex: 0, wordIndex: 0 });
  assert.deepEqual(VoxLrc.findActivePosition(doc.lines, 5.6), { lineIndex: 0, wordIndex: 1 });
  assert.deepEqual(VoxLrc.findActivePosition(doc.lines, 10.5), { lineIndex: 1, wordIndex: -1 });
});
