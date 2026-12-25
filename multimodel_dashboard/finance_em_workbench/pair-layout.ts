export const pairBox = { x: 0, y: 0, w: 546, h: 388 };
export const pairWidth = 154;
export const pairHeight = 54;

type Point = {x: number; y: number};
const x = [15, 196, 377] as const;
const y = [28, 126, 224, 322] as const;
const slots: Record<string, [0|1|2, 0|1|2|3]> = {
  v: [0, 0], gqa: [1, 0], o: [2, 0], mlp: [2, 1], down: [2, 2],
  joint: [1, 2], query: [1, 3], bypass: [0, 2], qdown: [2, 3],
};

export function pairPosition(id: string): Point {
  const [col, row] = slots[id];
  return {x: x[col], y: y[row]};
}

export function pairPath(source: string, target: string): string {
  const a = pairPosition(source);
  const b = pairPosition(target);
  if (a.y === b.y) {
    return `M ${a.x + pairWidth} ${a.y + pairHeight / 2} H ${b.x - 5}`;
  }
  const rightToLeft = b.x < a.x;
  const startX = a.x + (rightToLeft ? 34 : pairWidth / 2);
  const endX = b.x + (source === "o" && target === "bypass" ? 31 : pairWidth / 2);
  const startY = a.y + pairHeight;
  const endY = b.y - 5;
  const turn = source === "o" && target === "bypass" ? startY + 28 : (startY + endY) / 2;
  return `M ${startX} ${startY} C ${startX} ${turn}, ${endX} ${turn}, ${endX} ${endY}`;
}
