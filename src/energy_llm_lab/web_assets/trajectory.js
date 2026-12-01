const measures = {
  temperatures_c: { title: "Температура воды в баке", unit: "°С" },
  energy_kwh: { title: "Накопленный расход электроэнергии", unit: "кВт·ч" },
};
const secondsPerMinute = 60;
const secondsPerHour = 3600;
const namespace = "http://www.w3.org/2000/svg";

function lowerBound(times, time) {
  let left = 0, right = times.length - 1;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (times[mid] < time) left = mid + 1; else right = mid;
  }
  return left;
}

function valueAt(times, values, time) {
  const end = lowerBound(times, time);
  if (end === 0 || times[end] <= time) return values[end];
  const start = end - 1;
  const fraction = (time - times[start]) / (times[end] - times[start]);
  return values[start] + fraction * (values[end] - values[start]);
}

function aligned(reference, candidate, measure) {
  const times = candidate
    ? [...new Set([...reference.times_s, ...candidate.times_s])].sort((a, b) => a - b)
    : reference.times_s;
  const values = [reference, ...(candidate ? [candidate] : [])].map(trace =>
    times.map(time => valueAt(trace.times_s, trace[measure], time))
  );
  return { times, values };
}

function deficitAreas(times, values, periods, limit) {
  const areas = [];
  for (const { start_s, end_s } of periods) {
    const boundary = time => [time, valueAt(times, values, time)];
    const observations = [
      boundary(start_s),
      ...times.slice(lowerBound(times, start_s), lowerBound(times, end_s))
        .filter(time => start_s < time).map(time => boundary(time)),
      boundary(end_s),
    ];
    let area = [];
    for (let i = 1; i < observations.length; i++) {
      const [a, low] = observations[i - 1];
      const [b, high] = observations[i];
      if (low >= limit && high >= limit) continue;
      const crosses = (low < limit) !== (high < limit);
      const cross = crosses ? a + (limit - low) * (b - a) / (high - low) : null;
      if (!area.length) area.push(low < limit ? [a, low] : [cross, limit]);
      area.push(high < limit ? [b, high] : [cross, limit]);
      if (high >= limit || i === observations.length - 1) {
        areas.push([[area[0][0], limit], ...area, [area.at(-1)[0], limit]]);
        area = [];
      }
    }
  }
  return areas;
}

function mark(parent, tag, attributes, label) {
  const node = document.createElementNS(namespace, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}

function path(points, x, y) {
  return points.map(([time, value], index) =>
    `${index ? "L" : "M"}${x(time).toFixed(2)},${y(value).toFixed(2)}`
  ).join(" ");
}

function plotAxes(svg, { width, height, scenario, low, high, unit, showTime, format }) {
  const left = 47, right = width - 20, top = 19, bottom = height - (showTime ? 26 : 5);
  const rough = (high - low) / 4 || 1;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const interval = ([1, 2, 5, 10].find(value => value * magnitude >= rough) ?? 10) * magnitude;
  const start = Math.floor(low / interval);
  const end = Math.max(start + 1, Math.ceil(high / interval));
  const x = seconds => left + seconds / scenario.horizon_s * (right - left);
  const y = value => bottom - (value / interval - start) / (end - start) * (bottom - top);

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();
  for (const { start_s, end_s } of scenario.demand) {
    mark(svg, "rect", {
      x: x(start_s), y: top, width: x(end_s) - x(start_s), height: bottom - top,
      fill: "var(--draw)",
    });
  }
  for (let tick = start; tick <= end; tick++) {
    const value = tick * interval;
    const position = y(value);
    mark(svg, "line", {
      x1: left, x2: right, y1: position, y2: position,
      stroke: value ? "var(--plot-grid)" : "var(--muted)",
      "stroke-dasharray": value ? "2 4" : "none",
    });
    mark(svg, "text", { x: left - 7, y: position + 4, "text-anchor": "end" }, format.format(value));
  }
  if (showTime) {
    const count = width < 330 ? 3 : 4;
    for (let i = 0; i <= count; i++) {
      const time = i * scenario.horizon_s / count;
      mark(svg, "text", {
        x: x(time), y: height - 7, "text-anchor": "middle",
      }, `${format.format(time / secondsPerHour)} ч`);
    }
  }
  mark(svg, "text", { x: 0, y: 13 }, unit);
  return { x, y, top, bottom, width, left, right };
}

function line(svg, points, axes, stroke, dashed = false) {
  mark(svg, "path", {
    d: path(points, axes.x, axes.y), fill: "none", stroke,
    "stroke-width": 1.8, "stroke-dasharray": dashed ? "5 2.5" : "none", "stroke-linejoin": "round",
  });
}

function cursor(svg, axes, values, colors) {
  const guide = mark(svg, "line", {
    y1: axes.top, y2: axes.bottom, stroke: "var(--muted)", "stroke-dasharray": "2 3",
    "pointer-events": "none",
  });
  const markers = colors.map(fill =>
    mark(svg, "circle", { r: 3.3, fill, "pointer-events": "none" })
  );
  return (seconds, index) => {
    const x = axes.x(seconds);
    guide.setAttribute("x1", x);
    guide.setAttribute("x2", x);
    markers.forEach((marker, series) => {
      marker.setAttribute("cx", x);
      marker.setAttribute("cy", axes.y(values[series][index]));
    });
  };
}

function timeLabel(seconds) {
  const digits = value => String(value).padStart(2, "0");
  const hour = digits(Math.floor(seconds / secondsPerHour));
  const minute = digits(Math.floor(seconds / secondsPerMinute) % secondsPerMinute);
  const second = seconds % secondsPerMinute;
  return `${hour}:${minute}${second ? ":" + digits(second) : ""}`;
}

export function createTrajectoryView({ number, quantity }) {
  const $ = id => document.getElementById(id);
  const chart = $("chart");
  const plot = $("plot");
  const differencePlot = $("difference-plot");
  const time = $("plot-time");
  const buttons = [...document.querySelectorAll("[data-plot]")];
  let measure = "temperatures_c";
  let input;
  let frames;
  let cursors = [];
  let index;

  function selectFrame(next) {
    index = next;
    const seconds = frames.times[index];
    const { unit } = measures[measure];
    time.value = index;
    time.setAttribute("aria-valuetext", timeLabel(seconds));
    $("plot-clock").textContent = timeLabel(seconds);
    const [reference, candidate] = frames.values;
    const readings = [`Термостат ${quantity(reference[index], unit)}`];
    if (candidate) {
      readings.push(`Выбранная стратегия ${quantity(candidate[index], unit)}`);
      if (measure === "temperatures_c") {
        readings.push(`Разность ${quantity(candidate[index] - reference[index], unit, true)}`);
      }
    }
    $("plot-values").textContent = readings.join(" · ");
    for (const update of cursors) update(seconds, index);
  }

  function bindPointer(svg, axes) {
    svg.onpointermove = event => {
      if (event.pointerType === "touch") return;
      const box = svg.getBoundingClientRect();
      const pixel = (event.clientX - box.left) * axes.width / box.width;
      if (pixel < axes.left || pixel > axes.right) return;
      const seconds = (pixel - axes.left) / (axes.right - axes.left) * input.scenario.horizon_s;
      const i = lowerBound(frames.times, seconds);
      const previous = i > 0 && seconds - frames.times[i - 1] < frames.times[i] - seconds;
      selectFrame(previous ? i - 1 : i);
    };
  }

  function draw() {
    if (!frames || chart.clientWidth < 100) return;
    const { scenario, candidate } = input;
    const { times, values } = frames;
    const width = chart.clientWidth;
    const temperature = measure === "temperatures_c";
    const compare = temperature && Boolean(candidate);
    const hasDemand = scenario.demand.length > 0;
    const service = scenario.service_min_c;
    const dataLow = Math.min(...values.map(series => Math.min(...series)));
    const dataHigh = Math.max(...values.map(series => Math.max(...series)));
    const low = temperature ? Math.min(dataLow, hasDemand ? service : dataLow) - 1 : 0;
    const high = temperature ? Math.max(dataHigh, hasDemand ? service : dataHigh) + 1 : dataHigh;
    const axes = plotAxes(plot, {
      width, height: width < 380 ? 175 : 210, scenario,
      low, high, unit: measures[measure].unit, showTime: !compare, format: number,
    });

    const areas = compare ? deficitAreas(times, values[1], scenario.demand, service) : [];
    for (const area of areas) {
      mark(plot, "path", { d: path(area, axes.x, axes.y) + " Z", fill: "var(--underheat-fill)", "data-deficit": "" });
    }
    if (temperature) {
      for (const { start_s, end_s } of scenario.demand) {
        mark(plot, "line", {
          x1: axes.x(start_s), x2: axes.x(end_s), y1: axes.y(service), y2: axes.y(service),
          stroke: "var(--warn)", "stroke-dasharray": "3 3",
        });
      }
    }
    const colors = ["var(--trace-base)", ...(candidate ? ["var(--trace-candidate)"] : [])];
    values.forEach((series, i) =>
      line(plot, times.map((second, j) => [second, series[j]]), axes, colors[i], i === 1)
    );
    cursors = [cursor(plot, axes, values, colors)];
    bindPointer(plot, axes);

    $("difference").hidden = !compare;
    $("demand-key").hidden = !hasDemand;
    $("threshold-key").hidden = !temperature || !hasDemand;
    $("underheat-key").hidden = areas.length === 0;
    $("threshold-note").textContent = `Минимум при расходе ${quantity(service, "°С")}`;
    if (compare) {
      const delta = values[1].map((value, i) => value - values[0][i]);
      const bottom = Math.min(0, ...delta), top = Math.max(0, ...delta);
      const padding = Math.max(.1, (top - bottom) * .06);
      const difference = plotAxes(differencePlot, {
        width, height: 125, scenario, low: bottom - padding, high: top + padding,
        unit: "°С", showTime: true, format: number,
      });
      line(differencePlot, times.map((second, i) => [second, delta[i]]), difference, colors[1]);
      cursors.push(cursor(differencePlot, difference, [delta], [colors[1]]));
      bindPointer(differencePlot, difference);
    }
    selectFrame(index);
  }

  function setMeasure(next) {
    measure = next;
    $("plot-heading").textContent = measures[measure].title;
    for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.plot === measure));
    if (input) {
      frames = aligned(input.reference, input.candidate, measure);
      draw();
    }
  }

  for (const button of buttons) button.addEventListener("click", () => setMeasure(button.dataset.plot));
  time.addEventListener("input", () => selectFrame(Number(time.value)));
  new ResizeObserver(draw).observe(chart);

  return {
    clear() {
      input = null;
      frames = null;
      chart.hidden = true;
      $("plot-legend").hidden = true;
      $("time-control").hidden = true;
    },
    show({ scenario, reference, candidate, label }) {
      input = { scenario, reference, candidate };
      frames = aligned(reference, candidate, measure);
      index = frames.times.length - 1;
      time.max = index;
      chart.hidden = false;
      $("plot-legend").hidden = false;
      $("time-control").hidden = false;
      $("candidate-key").hidden = !candidate;
      $("legend-candidate").textContent = label;
      draw();
    },
  };
}
