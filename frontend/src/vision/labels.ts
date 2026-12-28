import coco80 from "../../../backend/models/coco80.json";
import hagrid18 from "../../../backend/models/hagrid18.json";

export const DEFAULT_COCO_LABELS: string[] = coco80;
export const DEFAULT_HAGRID_LABELS: string[] = hagrid18;

export async function loadLabels(url: string, fallback: string[]): Promise<string[]> {
  try {
    const resp = await fetch(url);
    if (!resp.ok) return fallback;
    const data = await resp.json();
    if (Array.isArray(data) && data.every((item) => typeof item === "string")) {
      return data;
    }
    return fallback;
  } catch {
    return fallback;
  }
}
