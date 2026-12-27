// The surrounding article and the example table are readable without JavaScript.
async function enableStepInspector(figure) {
  const response = await fetch(figure.dataset.steps);
  if (!response.ok) return;
  const { steps } = await response.json();
  if (steps.length !== 100 || steps.some((row, i) => row.step !== i + 1)) return;

  const slider = figure.querySelector('input');
  const output = figure.querySelector('output');
  const cursor = figure.querySelector('[data-cursor]');
  const trace = figure.querySelector('polyline');
  const x = step => 42 + (step - 1) * 4;
  const y = loss => 146 - (loss - 6) * 16;
  trace.setAttribute('points', steps.map(row => x(row.step) + ',' + y(row.loss_per_target)).join(' '));
  function showStep() {
    const row = steps[slider.valueAsNumber - 1];
    const position = x(row.step);
    cursor.setAttribute('x1', position);
    cursor.setAttribute('x2', position);
    output.textContent = [
      '第 ' + row.step + ' 步',
      'loss ' + row.loss_per_target.toFixed(3),
      row.supervised_targets + ' 个目标',
      '梯度范数 ' + row.gradient_l2_before_clipping.toFixed(3),
      '调度后学习率 ' + Number(row.learning_rate_after_scheduler_step.toPrecision(5)),
    ].join(' · ');
  }
  slider.addEventListener('input', showStep);
  showStep();
  figure.hidden = false;
}

for (const figure of document.querySelectorAll('[data-steps]')) {
  enableStepInspector(figure).catch(() => { figure.hidden = true; });
}
