import { render, screen } from '@testing-library/react';
import App from './App';

test('shows the title and the upload prompt', () => {
  render(<App />);
  expect(screen.getByRole('heading', { name: 'Explain My Model' })).toBeInTheDocument();
  expect(screen.getByText(/drag and drop an image/i)).toBeInTheDocument();
});
