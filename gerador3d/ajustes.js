// Defeitos conhecidos de alguns modelos (vistos um a um só na 1ª geração).

/** Modelos ruins demais para treinar: começam desmarcados e com aviso na lista. */
export const BAD = {
  23: 'modelo esticado', // Ekans, Dratini e Dragonair vêm retos como uma vareta
  147: 'modelo esticado',
  148: 'modelo esticado',
};

/** Materiais de chama que vêm em preto e branco no arquivo: são pintados de laranja e amarelo. */
export const FLAMES = {
  6: ['Material_15', 'Material_16'],
  78: ['FireCoreA', 'FireStenA'],
  126: ['FireCoreA_mat', 'FireStenA_mat'],
};
